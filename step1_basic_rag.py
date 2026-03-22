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
  Step 1: 기본 RAG 파이프라인 (수동 구현)
============================================================
  작성일: 2026-03-22
  작성자: Antigravity AI Assistant

  학습 목표:
    - 문서 로딩 및 텍스트 청킹의 원리 이해
    - 벡터 임베딩의 개념과 생성 방법 학습
    - 코사인 유사도를 이용한 검색 원리 이해
    - LLM에 컨텍스트를 전달하여 답변 생성하는 과정 학습

  핵심 개념:
    RAG = Retrieval(검색) + Augmented(증강) + Generation(생성)
    1. 문서를 작은 조각(청크)으로 나눈다
    2. 각 청크를 벡터(숫자 배열)로 변환한다
    3. 질문도 벡터로 변환한 뒤, 가장 유사한 청크를 찾는다
    4. 찾은 청크를 LLM에 전달하여 답변을 생성한다
============================================================
"""

import os
import glob
import logging
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
import ollama

# 로깅 설정: 프로그램의 진행 상황을 터미널에 깨끗하게 보여줍니다.
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# 1단계: 문서 로딩
# ──────────────────────────────────────────────
def load_documents(docs_dir: str) -> list[dict]:
    """
    지정 디렉터리에서 모든 .txt 파일을 읽어옵니다.
    신입사원 가이드: RAG의 시작은 '데이터(문서) 로드'입니다.
    """
    documents = []
    txt_files = glob.glob(os.path.join(docs_dir, "*.txt"))

    if not txt_files:
        logger.warning(f"⚠️ {docs_dir} 폴더에 .txt 파일이 없습니다.")
        return []

    for file_path in txt_files:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
        documents.append({
            "content": content,
            "source": os.path.basename(file_path)
        })
        logger.info(f"📄 로드 완료: {os.path.basename(file_path)} ({len(content)}자)")

    return documents


# ──────────────────────────────────────────────
# 2단계: 텍스트 청킹 (Chunking)
# ──────────────────────────────────────────────
def split_into_chunks(documents: list[dict],
                      chunk_size: int = 300,
                      chunk_overlap: int = 50) -> list[dict]:
    """
    문서를 작은 청크로 분할합니다.

    왜 청킹이 필요한가?
      - LLM의 컨텍스트 윈도우 크기 제한
      - 작은 단위로 나눠야 정밀한 검색 가능
      - 관련 없는 내용이 섞이는 것을 방지

    매개변수:
      chunk_size: 각 청크의 최대 글자 수
      chunk_overlap: 청크 간 겹치는 글자 수 (문맥 유지를 위해)
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # 한국어에 적합한 구분자 설정
        separators=["\n\n", "\n", ".", " ", ""]
    )

    chunks = []
    for doc in documents:
        split_texts = text_splitter.split_text(doc["content"])
        for i, text in enumerate(split_texts):
            chunks.append({
                "content": text,
                "source": doc["source"],
                "chunk_id": f"{doc['source']}_chunk_{i}"
            })

    print(f"  📦 총 {len(chunks)}개 청크 생성 완료")
    return chunks


# ──────────────────────────────────────────────
# 3단계: 벡터 임베딩 생성
# ──────────────────────────────────────────────
def create_embeddings(chunks: list[dict],
                      model_name: str = "paraphrase-multilingual-MiniLM-L12-v2") -> tuple:
    """
    각 청크를 벡터(숫자 배열)로 변환합니다.
    신입사원 가이드: '임베딩'은 텍스트의 의미를 컴퓨터가 이해할 수 있는 좌표(벡터)로 바꾸는 핵심 과정입니다.
    """
    logger.info(f"🔄 다국어 임베딩 모델 로딩 중: {model_name}")
    model = SentenceTransformer(model_name)

    # 모든 청크의 텍스트를 벡터로 변환
    texts = [chunk["content"] for chunk in chunks]
    embeddings = model.encode(texts, show_progress_bar=True)

    logger.info(f"✅ 임베딩 완료: {embeddings.shape[0]}개 벡터 생성 (%d차원)" % embeddings.shape[1])

    return model, embeddings


# ──────────────────────────────────────────────
# 4단계: 유사도 검색 (코사인 유사도)
# ──────────────────────────────────────────────
def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    두 벡터 간의 코사인 유사도를 계산합니다.

    코사인 유사도 공식:
      similarity = (A · B) / (||A|| × ||B||)

    범위: -1 ~ 1
      1에 가까울수록 유사, 0은 무관, -1은 반대
    """
    dot_product = np.dot(vec_a, vec_b)
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    return dot_product / (norm_a * norm_b)


def search_similar_chunks(query: str,
                          model: SentenceTransformer,
                          chunks: list[dict],
                          embeddings: np.ndarray,
                          top_k: int = 3) -> list[dict]:
    """
    질문과 가장 유사한 청크를 검색합니다.

    과정:
      1. 질문을 벡터로 변환
      2. 모든 청크 벡터와 코사인 유사도 계산
      3. 유사도가 높은 순으로 top_k개 반환
    """
    # 질문을 벡터로 변환
    query_embedding = model.encode([query])[0]

    # 모든 청크와의 유사도 계산
    similarities = []
    for i, chunk_embedding in enumerate(embeddings):
        sim = cosine_similarity(query_embedding, chunk_embedding)
        similarities.append((i, sim))

    # 유사도 높은 순으로 정렬
    similarities.sort(key=lambda x: x[1], reverse=True)

    # 상위 k개 반환
    results = []
    for idx, sim in similarities[:top_k]:
        results.append({
            **chunks[idx],
            "similarity": float(sim)
        })

    return results


# ──────────────────────────────────────────────
# 5단계: LLM으로 답변 생성
# ──────────────────────────────────────────────
def generate_answer(query: str,
                    retrieved_chunks: list[dict],
                    model_name: str = "llama3.2:3b") -> str:
    """
    검색된 청크를 컨텍스트로 LLM에 전달하여 답변을 생성합니다.

    프롬프트 구조:
      [시스템 메시지] - LLM의 역할과 규칙 설정
      [컨텍스트]     - 검색된 문서 청크
      [사용자 질문]  - 원래 질문
    """
    # 검색된 청크를 컨텍스트 문자열로 조합
    context_parts = []
    for i, chunk in enumerate(retrieved_chunks, 1):
        context_parts.append(
            f"[문서 {i}] (출처: {chunk['source']}, "
            f"유사도: {chunk['similarity']:.4f})\n{chunk['content']}"
        )
    context = "\n\n".join(context_parts)

    # 프롬프트 생성
    system_prompt = """당신은 주어진 참고 문서를 기반으로 질문에 답변하는 AI 어시스턴트입니다.

규칙:
1. 반드시 제공된 참고 문서의 내용만을 기반으로 답변하세요.
2. 참고 문서에 없는 내용은 "제공된 문서에서 해당 정보를 찾을 수 없습니다"라고 답하세요.
3. 답변 시 어느 문서에서 정보를 가져왔는지 출처를 밝혀주세요.
4. 한국어로 답변하세요."""

    user_prompt = f"""참고 문서:
{context}

질문: {query}

위 참고 문서를 기반으로 답변해 주세요."""

    # Ollama로 답변 생성
    response = ollama.chat(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
    )

    return response["message"]["content"]


# ──────────────────────────────────────────────
# 메인 실행
# ──────────────────────────────────────────────
def run_basic_rag():
    """Step 1: 기본 RAG 파이프라인 전체 실행"""
    logger.info("🚀 Step 1: 기본 RAG 파이프라인 시작 (수동 구현 모드)")

    # 샘플 문서 경로
    docs_dir = os.path.join(os.path.dirname(__file__), "sample_docs")

    # 1. 문서 로딩
    logger.info("1/5. 문서 로딩 단계")
    documents = load_documents(docs_dir)
    
    # 2. 텍스트 청킹
    logger.info("2/5. 텍스트 청킹(Chunking) 단계")
    chunks = split_into_chunks(documents, chunk_size=300, chunk_overlap=50)

    # 3. 임베딩 생성
    logger.info("3/5. 벡터 임베딩 생성 단계")
    embed_model, embeddings = create_embeddings(chunks)

    # 4. 질의응답 루프
    logger.info("4/5. 질의응답 준비 완료!")
    print("\n" + "-" * 60)
    print("  궁금한 것을 물어보세요! (종료: q 또는 quit)")
    print("-" * 60)

    while True:
        query = input("\n❓ 질문: ").strip()
        if query.lower() in ("quit", "q", "종료"):
            break
        if not query:
            continue

        # 유사 문서 검색 (여기서는 numpy로 직접 코사인 유사도를 계산합니다)
        logger.info(f"🔍 '{query}'와 관련된 문서 검색 중...")
        results = search_similar_chunks(
            query, embed_model, chunks, embeddings, top_k=2
        )

        # LLM 답변 생성
        logger.info("💬 LLM 답변 생성 중 (Ollama)...")
        answer = generate_answer(query, results)
        
        print(f"\n📚 [참고 문서]")
        for i, r in enumerate(results, 1):
            print(f"   {i}. {r['source']} (유사도: {r['similarity']:.4f})")
        
        print(f"\n🤖 [AI 답변]\n{answer}")
        print("-" * 60)

    logger.info("✅ Step 1 학습이 완료되었습니다!")


if __name__ == "__main__":
    run_basic_rag()
