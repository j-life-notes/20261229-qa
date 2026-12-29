"""Streamlit 客服。以 512 維問題向量查找既有的製造業問答。"""

import csv
import io
import json
import os
import wave
from pathlib import Path

import numpy as np
import psycopg
import streamlit as st
from dotenv import dotenv_values
from fastembed import TextEmbedding
from opencc import OpenCC
from psycopg.rows import dict_row


ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "qa_512.csv"
MODEL_NAME = "BAAI/bge-small-zh-v1.5"
DIMENSIONS = 512
RESULT_LIMIT = 3
MIN_SIMILARITY = 0.68
MAX_QUESTION_LENGTH = 500
MAX_AUDIO_SECONDS = 30
AUDIO_SAMPLE_RATE = 16000
EXAMPLES = (
    "新人看不懂紙本 SOP，怎麼辦？",
    "如何利用設備數據預測故障？",
    "什麼是首件檢驗？",
)
SUPABASE_SEARCH = """
    SELECT id, question, answer,
           1 - (embedding OPERATOR(extensions.<=>) %(query)s::extensions.vector) AS score
    FROM public.qa_512
    ORDER BY embedding OPERATOR(extensions.<=>) %(query)s::extensions.vector, id
    LIMIT %(limit)s
"""

STYLE = """
<style>
.stApp { background: #f1f4f6; color: #132c3b; }
[data-testid="stHeader"] { background: #f1f4f6; }
[data-testid="stMainBlockContainer"] { max-width: 1160px; padding-top: 3.3rem; }
.qa-hero {
    background: linear-gradient(112deg, #102d3d 0%, #184a52 100%);
    border-radius: 20px; padding: clamp(1.4rem, 4vw, 2.75rem);
    margin-bottom: 1.25rem; box-shadow: 0 12px 30px #132c3b1a;
}
.qa-hero h1 {
    color: #fff; margin: 0; padding: 0;
    font-size: clamp(1.9rem, 5vw, 3.3rem); letter-spacing: .015em;
}
.qa-hero p { color: #d6e9e8; margin: .8rem 0 0; max-width: 38rem; line-height: 1.65; }
.qa-reminder {
    margin-top: 1.1rem; border-top: 1px solid #cad6dd; padding-top: 1rem;
    color: #455b68; line-height: 1.65; font-size: .9rem;
}
.qa-reminder strong { color: #193a49; }
[data-testid="stChatMessage"] [data-testid="stText"] { white-space: pre-wrap; overflow-wrap: anywhere; }
[data-testid="stChatMessage"] {
    margin: .32rem 0; border: 1px solid #dce5e9; border-radius: 18px;
    padding: .9rem 1.05rem; background: #fff;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    margin-left: clamp(.3rem, 5vw, 2.7rem); background: #e2f2ee; border-color: #cce5de;
}
[data-testid="stForm"], [data-testid="stVerticalBlockBorderWrapper"] {
    background: #ffffff; border-radius: 16px;
}
[data-testid="stFormSubmitButton"] button {
    background-color: #075e57; border-color: #075e57; color: white; font-weight: 700;
}
[data-testid="stFormSubmitButton"] button:hover {
    background-color: #064d48; border-color: #064d48; color: white;
}
</style>
"""


class RecordingError(ValueError):
    """可直接呈現在頁面上的錄音輸入錯誤。"""


def database_url():
    """沿用本機測試頁面的連線變數。空白時使用本機 CSV。"""
    settings = dotenv_values(ROOT / ".env", encoding="utf-8-sig", interpolate=False)
    for key in ("QA_DATABASE_URL", "SUPABASE_DB_URL", "DATABASE_URL"):
        value = (os.getenv(key) or settings.get(key) or "").strip()
        if value:
            return value
    return ""


@st.cache_resource(show_spinner=False)
def embedding_model():
    cache_dir = os.getenv("FASTEMBED_CACHE_PATH") or str(ROOT / ".fastembed-cache")
    return TextEmbedding(model_name=MODEL_NAME, cache_dir=cache_dir, threads=4)


@st.cache_resource(show_spinner=False)
def speech_model():
    # 按下語音查詢時才載入模型。CPU 版可以在沒有 GPU 的電腦執行。
    from faster_whisper import WhisperModel

    return WhisperModel("base", device="cpu", compute_type="int8", cpu_threads=4)


@st.cache_data(show_spinner=False)
def read_index(path, modified_at):
    """首次查詢時讀取 CSV。檔案更新後重新建立記憶體索引。"""
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"id", "question", "answer", "embedding"}.issubset(reader.fieldnames or ()):
            raise ValueError("Missing required CSV columns")
        rows = list(reader)

    vectors = np.asarray([json.loads(row.pop("embedding")) for row in rows], dtype=np.float32)
    if not rows or vectors.shape != (len(rows), DIMENSIONS) or not np.isfinite(vectors).all():
        raise ValueError("Invalid CSV vector data")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if (norms == 0).any() or not np.isfinite(norms).all():
        raise ValueError("Invalid CSV vector norms")
    return rows, vectors / norms


def search_questions(question, url):
    # 語料的索引對象也是問題，查詢採用相同編碼方式，再計算餘弦相似度。
    embedding = np.asarray(next(embedding_model().embed([question])), dtype=np.float32)
    if embedding.shape != (DIMENSIONS,) or not np.isfinite(embedding).all():
        raise ValueError("Invalid question vector")
    norm = np.linalg.norm(embedding)
    if norm <= 0 or not np.isfinite(norm):
        raise ValueError("Invalid question vector norm")

    if url:
        vector = json.dumps(embedding.tolist(), separators=(",", ":"), allow_nan=False)
        with psycopg.connect(url, connect_timeout=5, sslmode="require", row_factory=dict_row) as conn:
            conn.execute("SET TRANSACTION READ ONLY")
            conn.execute("SET LOCAL statement_timeout = '5s'")
            return conn.execute(SUPABASE_SEARCH, {"query": vector, "limit": RESULT_LIMIT}).fetchall()

    rows, matrix = read_index(str(CSV_PATH), CSV_PATH.stat().st_mtime_ns)
    scores = matrix @ (embedding / norm)
    indices = np.argsort(-scores, kind="stable")[:RESULT_LIMIT]
    return [{**rows[index], "score": float(scores[index])} for index in indices]


def transcribe_recording(audio):
    # Streamlit 錄音使用 16 位元 PCM WAV。先解碼為 Whisper 所需的單聲道取樣。
    try:
        with wave.open(io.BytesIO(audio), "rb") as recording:
            sample_rate = recording.getframerate()
            channels = recording.getnchannels()
            frames = recording.getnframes()
            if recording.getsampwidth() != 2 or channels not in (1, 2) or not 8000 <= sample_rate <= 96000:
                raise RecordingError("無法讀取錄音，請重新錄製。")
            if not 0.4 <= frames / sample_rate <= MAX_AUDIO_SECONDS:
                raise RecordingError(f"請錄製 0.4 到 {MAX_AUDIO_SECONDS} 秒的問題。")
            raw_samples = recording.readframes(frames)
    except (EOFError, wave.Error):
        raise RecordingError("無法讀取錄音，請重新錄製。") from None

    if len(raw_samples) != frames * channels * 2:
        raise RecordingError("無法讀取錄音，請重新錄製。")
    samples = np.frombuffer(raw_samples, dtype="<i2").reshape(-1, channels)
    mono = samples.mean(axis=1, dtype=np.float32) / 32768
    if sample_rate != AUDIO_SAMPLE_RATE:
        target_positions = np.arange(round(frames * AUDIO_SAMPLE_RATE / sample_rate)) * sample_rate / AUDIO_SAMPLE_RATE
        mono = np.interp(target_positions, np.arange(frames), mono).astype(np.float32)

    segments, _ = speech_model().transcribe(
        mono,
        language="zh",
        beam_size=3,
        vad_filter=True,
        initial_prompt="製造業現場問答：標準作業程序、設備故障、首件檢驗、首件確認、物料、品質、換線、點檢、保養。",
    )
    text = "".join(segment.text for segment in segments).strip()
    return OpenCC("s2twp").convert(text)


def read_aloud(answer):
    # 傳入的答案只作為文字資料。跳脫 '<'，避免結束內嵌的 script。
    safe_answer = json.dumps(answer, ensure_ascii=True).replace("<", r"\u003c")
    control = """
<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
<style>
body { margin: 0; display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
       font: .85rem "Microsoft JhengHei", system-ui, sans-serif; color: #35535c; }
button { cursor: pointer; padding: 6px 12px; border-radius: 10px; border: 1px solid #bbd4ca;
         background: #ecf7f3; color: #174d45; font: inherit; }
button:hover { background: #d9eee7; }
button:disabled { opacity: .65; cursor: default; }
</style>
<button id="play" type="button">朗讀答案</button>
<button id="stop" type="button" disabled>停止</button>
<span id="status" role="status"></span>
<script>
const answer = __ANSWER__;
const play = document.getElementById("play");
const stop = document.getElementById("stop");
const status = document.getElementById("status");
if (!("speechSynthesis" in window)) {
  play.disabled = true;
  status.textContent = "此瀏覽器不支援朗讀";
} else {
  const synth = window.speechSynthesis;
  let speaking = null;
  const done = (message = "") => {
    speaking = null;
    stop.disabled = true;
    status.textContent = message;
  };
  play.onclick = () => {
    synth.cancel();
    const utterance = new SpeechSynthesisUtterance(answer);
    utterance.lang = "zh-TW";
    utterance.rate = 0.95;
    const voice = synth.getVoices().find(candidate => /^zh[-_]TW$/i.test(candidate.lang))
               || synth.getVoices().find(candidate => /^zh/i.test(candidate.lang));
    if (voice) utterance.voice = voice;
    utterance.onend = () => { if (speaking === utterance) done(); };
    utterance.onerror = () => {
      if (speaking === utterance) done("無法朗讀，請檢查瀏覽器的中文語音設定");
    };
    speaking = utterance;
    stop.disabled = false;
    status.textContent = "朗讀中";
    synth.speak(utterance);
  };
  stop.onclick = () => { done(); synth.cancel(); };
  window.addEventListener("pagehide", () => { if (speaking) synth.cancel(); });
}
</script></html>
"""
    st.iframe(control.replace("__ANSWER__", safe_answer), height=49, alt="答案朗讀控制")


def render_response(entry):
    with st.chat_message("user"):
        st.caption("你 · 語音轉文字" if entry["voice"] else "你")
        st.text(entry["question"])
    with st.chat_message("assistant"):
        st.caption("客服助手")
        if entry.get("error"):
            st.error(entry["error"])
            return
        matches = entry["matches"]
        if not matches:
            st.write("目前找不到足夠相近的問答。可以補上設備名稱、作業步驟或遇到的異常，再查一次。")
            return
        top, *others = matches
        st.markdown(top["answer"])
        st.caption(f"對應問題 · {top['question']}  ｜  相似度 {float(top['score']):.2f}")
        read_aloud(top["answer"])
        if others:
            with st.expander(f"其他相近問答（{len(others)}）"):
                for result in others:
                    st.markdown(f"**{result['question']}**")
                    st.markdown(result["answer"])
                    st.caption(f"相似度 {float(result['score']):.2f}")


def choose_example(question):
    st.session_state["question"] = question


def main():
    st.set_page_config(page_title="AI 線上客服系統", layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)
    st.markdown(
        '<header class="qa-hero"><h1>AI 線上客服系統</h1>'
        '<p>用文字或語音詢問工廠作業、設備與品質問題，從製造業問答庫找到相關回答。</p></header>',
        unsafe_allow_html=True,
    )
    if "conversation" not in st.session_state:
        st.session_state["conversation"] = []
    conversation = st.session_state["conversation"]
    url = database_url()

    chat_column, guide_column = st.columns([3, 1], gap="medium")
    with guide_column, st.container(border=True):
        st.markdown("#### 常見問題")
        for example in EXAMPLES:
            st.button(example, on_click=choose_example, args=(example,), width="stretch")
        st.divider()
        st.caption("資料來源")
        st.text("Supabase · qa_512" if url else "本機製造業問答庫")
        if st.button("清除對話", disabled=not conversation, width="stretch"):
            conversation.clear()
            st.rerun()

    with chat_column:
        chat_area = st.container()
        with st.form("query", clear_on_submit=True):
            question = st.text_area(
                "輸入問題", key="question", placeholder="例如：遇到設備異常，要先通知誰？",
                max_chars=MAX_QUESTION_LENGTH, height=90,
            ).strip()
            audio = st.audio_input("或用麥克風錄製問題（最多 30 秒）", sample_rate=AUDIO_SAMPLE_RATE)
            submitted = st.form_submit_button("送出查詢", type="primary", width="stretch")
        if submitted:
            if not question and audio is not None:
                try:
                    with st.spinner("正在將錄音轉成文字…"):
                        question = transcribe_recording(audio.getvalue())[:MAX_QUESTION_LENGTH]
                except RecordingError as error:
                    st.warning(str(error))
                except Exception:
                    st.error("語音模型暫時無法使用。請確認首次模型下載所需的網路，或改用文字查詢。")
                else:
                    if not question:
                        st.warning("未辨識到清楚的語音，請靠近麥克風重錄。")
                is_voice = bool(question)
            else:
                is_voice = False
                if not question:
                    st.warning("請輸入問題或錄一段語音。")

            if question:
                entry = {"question": question, "voice": is_voice, "matches": []}
                try:
                    with st.spinner("正在搜尋相近的製造業問答…"):
                        matches = search_questions(question, url)
                        entry["matches"] = [result for result in matches if result["score"] >= MIN_SIMILARITY]
                except psycopg.Error:
                    entry["error"] = "暫時無法查詢 Supabase。請確認資料庫連線及 public.qa_512 是否可讀。"
                except Exception:
                    entry["error"] = "目前無法完成向量查詢。請確認模型可載入，以及問答資料檔格式正確。"
                conversation.append(entry)

        with chat_area:
            with st.chat_message("assistant"):
                st.caption("客服助手")
                st.write("您好！請輸入或錄下您想查詢的問題，我會從問答庫找出相關回答。")
            for entry in conversation:
                render_response(entry)

    st.markdown(
        '<footer class="qa-reminder"><strong>使用提醒</strong><br>'
        '此模型僅供展示。實際作業請依廠內核准文件及權責人員指示執行。</footer>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
