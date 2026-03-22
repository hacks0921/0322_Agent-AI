# pyright: reportUnknownMemberType=false
# pyright: reportMissingTypeArgument=false
# pyright: reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false
# pyright: reportUnknownParameterType=false
# pyright: reportUnknownLambdaType=false
# pyright: reportReturnType=false
# pyright: reportAny=false
# pyright: reportImplicitStringConcatenation=false
"""
============================================================
  Step 3: Gradio 대화형 RAG 인터페이스
============================================================
  작성일: 2026-03-22
  작성자: Antigravity AI Assistant

  학습 목표:
    - Gradio를 활용한 웹 기반 챗봇 인터페이스 구축
    - 대화 히스토리 관리 방법 학습
    - 검색된 문서 출처 표시 기능 구현
    - 실시간 스트리밍 응답 구현

  Step 2에서 구축한 VectorStoreRAG를 그대로 활용하면서,
  사용자가 웹 브라우저에서 편리하게 질의할 수 있는 UI를 추가합니다.
============================================================
"""

import os
import sys
import socket
import subprocess
import logging
import glob
import chromadb
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
import ollama
import gradio as gr
import numpy as np

# 로깅 설정: 모든 단계의 진행 상황을 기록합니다.
logger = logging.getLogger(__name__)

# Windows 터미널에서 이모지(UTF-8) 출력이 깨지는 문제를 해결합니다.
if sys.platform == "win32":
    try:
        if sys.stdout.encoding != "utf-8":
            sys.stdout.reconfigure(encoding="utf-8")  # type: ignore
    except Exception:
        pass


class ChatRAG:
    """
    대화형 RAG 시스템

    특징:
      - 대화 히스토리를 고려한 답변 생성
      - 검색된 문서 출처를 별도로 표시
      - Ollama 스트리밍 응답 지원
    """

    def __init__(self):
        """시스템 초기화"""
        logger.info("🔄 RAG 시스템 초기화 중 (다국어 모델 로드)...")
        self.embed_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

        db_dir = os.path.join(os.path.dirname(__file__), "chroma_db")
        self.client = chromadb.PersistentClient(path=db_dir)
        self.collection = self.client.get_or_create_collection(
            name="rag_multilingual",
            metadata={"hnsw:space": "cosine"}
        )
        logger.info(f"✅ 시스템 준비 완료! [보관된 문서: {self.collection.count()}개]")

        # 문서가 없으면 자동 인덱싱
        if self.collection.count() == 0:
            self._index_documents()

    def _get_text(self, content):
        """Gradio 6.0+의 리스트 형태 메시지에서 텍스트를 추출합니다."""
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    return item.get("text", "")
                if isinstance(item, dict) and "text" in item:
                    return item["text"]
        return str(content)

    def _index_documents(self):
        """샘플 문서를 인덱싱합니다."""
        docs_dir = os.path.join(os.path.dirname(__file__), "sample_docs")
        txt_files = glob.glob(os.path.join(docs_dir, "*.txt"))

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=300,
            chunk_overlap=50,
            separators=["\n\n", "\n", ".", " ", ""]
        )

        all_ids, all_texts, all_metadatas, all_embeddings = [], [], [], []

        for file_path in txt_files:
            filename = os.path.basename(file_path)
            category = filename.split("_")[0] if "_" in filename else "general"

            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()

            chunks = text_splitter.split_text(content)
            for i, chunk_text in enumerate(chunks):
                all_ids.append(f"{filename}_chunk_{i}")
                all_texts.append(chunk_text)
                all_metadatas.append({
                    "source": filename,
                    "category": category,
                    "chunk_index": i
                })

        all_embeddings = self.embed_model.encode(all_texts).tolist()
        self.collection.add(
            ids=all_ids,
            documents=all_texts,
            metadatas=all_metadatas,
            embeddings=all_embeddings
        )
        print(f"✅ {len(all_ids)}개 문서 청크 인덱싱 완료")

    def search(self, query: str, top_k: int = 3) -> dict:
        """유사 문서를 검색합니다."""
        # 임베딩 생성 및 2D 형식 강제 (ChromaDB 기대 형식: [[v1], [v2], ...])
        # sentence_transformers 버전에 따라 encode(str)이 1D 또는 2D일 수 있음
        import numpy as np
        emb = self.embed_model.encode(query)
        # 1D로 평탄화 후 리스트로 감싸서 2D [[...]] 생성
        query_embedding = [np.array(emb).flatten().tolist()]
        
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )
        return results

    def format_sources(self, search_results: dict) -> str:
        """검색된 문서의 출처를 포맷팅합니다."""
        # 검색 결과가 비어있는 경우 방어 처리
        docs = search_results.get("documents", [[]])
        if not docs or not docs[0]:
            return "검색된 문서가 없습니다."

        sources = []
        for i in range(len(docs[0])):
            meta = search_results["metadatas"][0][i]
            dist = search_results["distances"][0][i]
            similarity = 1 - dist
            doc_preview = search_results["documents"][0][i][:100]
            sources.append(
                f"📄 **문서 {i+1}** | 출처: `{meta['source']}` | "
                f"유사도: `{similarity:.4f}`\n"
                f"> {doc_preview}..."
            )
        return "\n\n".join(sources)

    def chat(self, message: str, history: list,
             model_name: str = "llama3.2:3b"):
        """
        대화형 RAG 응답을 스트리밍으로 생성합니다.
        """
        # Gradio 6.0 메시지 형식 처리 (리스트인 경우 처리)
        actual_message = self._get_text(message)
        
        # 1. 관련 문서 검색
        search_results = self.search(actual_message, top_k=3)

        # 2. 컨텍스트 구성
        context_parts = []
        for i in range(len(search_results["documents"][0])):
            doc = search_results["documents"][0][i]
            meta = search_results["metadatas"][0][i]
            context_parts.append(
                f"[문서 {i+1}] (출처: {meta['source']})\n{doc}"
            )
        context = "\n\n".join(context_parts)

        # 3. 대화 히스토리를 포함한 프롬프트 구성
        system_prompt = """당신은 주어진 참고 문서를 기반으로 질문에 답변하는 AI 어시스턴트입니다.

규칙:
1. 반드시 제공된 참고 문서의 내용만을 기반으로 답변하세요.
2. 참고 문서에 없는 내용은 "제공된 문서에서 해당 정보를 찾을 수 없습니다"라고 답하세요.
3. 답변 시 어느 문서에서 정보를 가져왔는지 출처를 밝혀주세요.
4. 한국어로 자연스럽게 답변하세요.
5. 이전 대화 맥락을 고려하여 답변하세요."""

        messages = [{"role": "system", "content": system_prompt}]

        # 이전 대화 추가 (최근 5턴만)
        recent_history = history[-10:] if len(history) > 10 else history
        for h in recent_history:
            messages.append({"role": h["role"], "content": h["content"]})

        # 현재 질문 + 검색 컨텍스트 추가
        user_message = f"""참고 문서:
{context}

질문: {message}

위 참고 문서를 기반으로 답변해 주세요."""

        messages.append({"role": "user", "content": user_message})

        # 검색 출처 정보를 먼저 표시 (Ollama 응답 대기 전 즉각적인 피드백 제공)
        source_info = self.format_sources(search_results)
        prefix = f"🔍 **검색된 참고 문서:**\n\n{source_info}\n\n---\n\n💬 **답변:**\n\n"
        yield prefix + "응답을 생성 중입니다..."

        # 4. 스트리밍 응답 생성
        response_text = ""
        stream = ollama.chat(
            model=model_name,
            messages=messages,
            stream=True
        )

        for chunk in stream:
            # Ollama 스트리밍: 속성 접근 방식 사용 (딕셔너리 방식은 버전에 따라 오류 발생)
            try:
                token = chunk.message.content or ""
            except AttributeError:
                token = chunk.get("message", {}).get("content", "")
            response_text += token
            # yield를 사용하여 실시간으로 UI에 텍스트 전달
            yield prefix + response_text


def create_gradio_interface(rag_system: ChatRAG) -> gr.Blocks:
    """
    Gradio 인터페이스를 생성합니다.

    Gradio Blocks API:
      - 가장 유연한 레이아웃 구성 방식
      - 커스텀 CSS, 이벤트 핸들링 가능
      - ChatInterface보다 세밀한 제어 가능
    """

    # ── 커스텀 CSS ──
    custom_css = """
    .main-title {
        text-align: center;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.2em;
        font-weight: bold;
        margin-bottom: 0.2em;
    }
    .subtitle {
        text-align: center;
        color: #6b7280;
        font-size: 1.1em;
        margin-bottom: 1em;
    }
    .info-box {
        background: linear-gradient(135deg, #f0f4ff 0%, #e8eeff 100%);
        border: 1px solid #c7d2fe;
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 16px;
    }
    """

    with gr.Blocks(
        title="RAG 학습 챗봇",
    ) as demo:

        # ── 헤더 ──
        _ = gr.HTML("""
            <div class="main-title">🤖 RAG 학습 챗봇</div>
            <div class="subtitle">
                Retrieval-Augmented Generation을 체험해보세요!
            </div>
        """)

        # ── 정보 박스 ──
        with gr.Accordion("ℹ️ 사용 안내", open=False):
            gr.Markdown("""
**이 챗봇은 아래 3개의 샘플 문서를 기반으로 답변합니다:**
- 📘 `python_basics.txt` - Python 기초 가이드
- 📗 `machine_learning.txt` - 머신러닝 기초 가이드
- 📙 `deep_learning.txt` - 딥러닝 기초 가이드

**RAG 작동 원리:**
1. 질문이 입력되면 벡터 DB에서 유사한 문서 청크를 검색합니다
2. 검색된 문서를 컨텍스트로 LLM에 전달합니다
3. LLM이 문서 기반으로 답변을 생성합니다

**예시 질문:**
- "Python의 자료형에는 어떤 것들이 있나요?"
- "지도학습과 비지도학습의 차이점은?"
- "트랜스포머 아키텍처란 무엇인가요?"
- "RAG가 무엇이고 왜 필요한가요?"
            """)

        # ── 챗봇 인터페이스 ──
        chatbot = gr.Chatbot(
            label="대화",
            height=500
        )

        with gr.Row():
            msg = gr.Textbox(
                placeholder="질문을 입력하세요... (예: Python의 함수 정의 방법을 알려주세요)",
                label="메시지",
                scale=9,
                container=False
            )
            submit_btn = gr.Button("전송 📤", scale=1, variant="primary")

        with gr.Row():
            clear_btn = gr.Button("🗑️ 대화 초기화", size="sm")
            info_text = gr.Markdown(
                f"*📊 인덱싱된 문서: {rag_system.collection.count()}개 청크 | "
                f"모델: llama3.2:latest*"
            )

        # ── 이벤트 핸들러 ──
        def user_message(message, history):
            """사용자 메시지를 히스토리에 추가"""
            actual_text = rag_system._get_text(message)
            if not actual_text.strip():
                return "", history
            history.append({"role": "user", "content": actual_text})
            return "", history

        def bot_response(history):
            """봇 응답을 스트리밍으로 생성"""
            if not history:
                return history

            last_user_msg = history[-1]["content"]
            history.append({"role": "assistant", "content": ""})

            # history[:-1] 에서도 각 메시지의 content가 리스트일 수 있으므로 정규화
            cleaned_history = []
            for h in history[:-1]:
                cleaned_history.append({
                    "role": h["role"],
                    "content": rag_system._get_text(h["content"])
                })

            for response in rag_system.chat(last_user_msg, cleaned_history):
                history[-1]["content"] = response
                yield history

        # 전송 버튼 클릭 이벤트
        submit_btn.click(
            user_message, [msg, chatbot], [msg, chatbot]
        ).then(
            bot_response, chatbot, chatbot
        )

        # Enter 키 이벤트
        msg.submit(
            user_message, [msg, chatbot], [msg, chatbot]
        ).then(
            bot_response, chatbot, chatbot
        )

        # 대화 초기화
        clear_btn.click(lambda: [], None, chatbot)

    return demo


# ──────────────────────────────────────────────
# 메인 실행
# ──────────────────────────────────────────────
def run_chat_rag():
    """Step 3: Gradio 대화형 RAG 실행"""
    logger.info("🚀 Step 3: Gradio 대화형 UI 실행")

    # 포트 7860이 사용 중인지 확인하고 정리
    try:
        import socket
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(('localhost', 7860)) == 0:
                print("⚠️ 포트 7860이 이미 사용 중입니다. 기존 프로세스를 정리해 주세요.")
    except Exception:
        pass

    print("\n🔄 RAG 시스템 초기화 중...")
    rag = ChatRAG()
    print("✅ RAG 시스템 준비 완료!")

    print("\n🌐 웹 인터페이스 시작 중...")
    demo = create_gradio_interface(rag)
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        css="""
        .main-title {
            text-align: center;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-size: 2.2em;
            font-weight: bold;
            margin-bottom: 0.2em;
        }
        .subtitle {
            text-align: center;
            color: #6b7280;
            font-size: 1.1em;
            margin-bottom: 1em;
        }
        """,
        theme=gr.themes.Soft()
    )


if __name__ == "__main__":
    run_chat_rag()
