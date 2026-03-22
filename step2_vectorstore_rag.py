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
  Step 2: ChromaDB 벡터 스토어를 활용한 RAG
============================================================
  작성일: 2026-03-22
  작성자: Antigravity AI Assistant

  학습 목표:
    - ChromaDB 벡터 데이터베이스 사용법 학습
    - 벡터 스토어에 문서 저장 및 검색 방법 이해
    - 메타데이터 필터링을 통한 정밀 검색 학습
    - Step 1의 수동 코사인 유사도 → 벡터 DB 자동 검색 전환

  Step 1과의 차이점:
    Step 1: 직접 임베딩 생성 + NumPy 유사도 계산
    Step 2: ChromaDB가 임베딩과 검색을 자동 처리
============================================================
"""

import os
import glob
import chromadb
import logging
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
import ollama

# 프로젝트 전반에 동일한 로깅 형식을 사용합니다.
logger = logging.getLogger(__name__)


class VectorStoreRAG:
    """
    ChromaDB 벡터 스토어 기반 RAG 시스템

    ChromaDB란?
      - 오픈소스 벡터 데이터베이스
      - 임베딩 저장, 검색, 필터링 기능 내장
      - 로컬에서 간편하게 사용 가능
      - 영속적 저장소(디스크) 또는 인메모리 모드 지원
    """

    def __init__(self, persist_dir: str = "./chroma_db",
                 collection_name: str = "rag_multilingual",
                 embedding_model: str = "paraphrase-multilingual-MiniLM-L12-v2"):
        """
        RAG 시스템을 초기화합니다.

        매개변수:
          persist_dir: ChromaDB 데이터 저장 경로
          collection_name: 컬렉션(테이블) 이름
          embedding_model: 사용할 임베딩 모델명
        """
        self.persist_dir = persist_dir  # pyright: ignore[reportUnannotatedClassAttribute]
        self.collection_name = collection_name  # pyright: ignore[reportUnannotatedClassAttribute]

        # ── 임베딩 모델 로딩 ──
        logger.info(f"🔄 다국어 임베딩 모델 로딩: {embedding_model}")
        self.embed_model: SentenceTransformer = SentenceTransformer(embedding_model)

        # ── ChromaDB 클라이언트 생성 ──
        # PersistentClient: 데이터가 디스크에 저장됨 (앱 재시작 후에도 유지)
        # Client(): 인메모리 모드 (앱 종료 시 데이터 삭제)
        print(f"📁 ChromaDB 초기화: {persist_dir}")
        self.client = chromadb.PersistentClient(path=persist_dir)  # pyright: ignore[reportUnannotatedClassAttribute]

        # ── 컬렉션 생성 또는 가져오기 ──
        # 컬렉션 = 관계형 DB의 테이블과 비슷한 개념
        self.collection = self.client.get_or_create_collection(  # pyright: ignore[reportUnannotatedClassAttribute]
            name=collection_name,
            metadata={
                # 거리 측정 방식 설정
                # "cosine": 코사인 유사도 (방향 기반, 가장 일반적)
                # "l2": 유클리디안 거리
                # "ip": 내적 (Inner Product)
                "hnsw:space": "cosine"
            }
        )
        print(f"✅ 컬렉션 준비 완료: '{collection_name}' "
              f"(기존 문서: {self.collection.count()}개)")

    def load_and_index_documents(self, docs_dir: str,
                                  chunk_size: int = 300,
                                  chunk_overlap: int = 50):
        """
        문서를 로드하여 벡터 스토어에 인덱싱합니다.

        Step 1에서는 이 과정을 별도 함수로 나누어 수행했지만,
        실무에서는 이렇게 하나의 메서드로 통합하여 처리합니다.
        """
        # 이미 인덱싱된 문서가 있으면 스킵
        if self.collection.count() > 0:
            print(f"  ℹ️  이미 {self.collection.count()}개 문서가 인덱싱되어 있습니다.")
            print("  (새로 인덱싱하려면 chroma_db 폴더를 삭제하세요)")
            return

        print("\n📌 문서 인덱싱 시작...")

        # 1. 문서 로딩
        txt_files = glob.glob(os.path.join(docs_dir, "*.txt"))
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ".", " ", ""]
        )

        all_ids = []       # 청크 고유 ID
        all_texts = []     # 청크 텍스트
        all_metadatas = [] # 청크 메타데이터
        all_embeddings = [] # 청크 임베딩 벡터

        for file_path in txt_files:
            filename = os.path.basename(file_path)
            # 파일명에서 카테고리 추출 (예: python_basics.txt → python)
            category = filename.split("_")[0] if "_" in filename else "general"

            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()

            # 2. 청킹
            chunks = text_splitter.split_text(content)
            print(f"  📄 {filename}: {len(chunks)}개 청크")

            for i, chunk_text in enumerate(chunks):
                chunk_id = f"{filename}_chunk_{i}"
                all_ids.append(chunk_id)
                all_texts.append(chunk_text)

                # 메타데이터: 검색 시 필터링에 사용 가능
                all_metadatas.append({
                    "source": filename,
                    "category": category,
                    "chunk_index": i,
                    "char_count": len(chunk_text)
                })

        # 3. 임베딩 생성 (일괄 처리)
        logger.info(f"🔄 {len(all_texts)}개 문서 조각의 임베딩 생성 중...")
        # encode 결과는 numpy 배열이므로 리스트로 변환해줍니다.
        all_embeddings = self.embed_model.encode(
            all_texts, show_progress_bar=True
        ).tolist()

        # 4. ChromaDB에 저장
        self.collection.add(
            ids=all_ids,
            documents=all_texts,
            metadatas=all_metadatas,
            embeddings=all_embeddings
        )

        logger.info(f"✅ 인덱싱 완료! {self.collection.count()}개의 데이터가 저장되었습니다.")


    def search(self, query: str, top_k: int = 3,
               category_filter: str = None) -> dict:  # pyright: ignore[reportArgumentType]
        """
        질문과 유사한 문서를 검색합니다.

        매개변수:
          query: 검색할 질문
          top_k: 반환할 결과 수
          category_filter: 카테고리 필터 (예: "python", "machine")

        ChromaDB 검색 방식:
          - query_texts 사용: ChromaDB가 자동으로 임베딩 변환 후 검색
          - query_embeddings 사용: 직접 임베딩을 전달하여 검색 (더 유연)
        """
        # 질문을 임베딩으로 변환
        query_embedding = self.embed_model.encode([query]).tolist()

        # 필터 조건 설정
        where_filter = None
        if category_filter:
            # 메타데이터 기반 필터링
            # $eq: 일치, $ne: 불일치, $gt/$lt: 크기 비교
            # $in: 목록 포함, $contains: 문자열 포함
            where_filter = {"category": {"$eq": category_filter}}

        # ChromaDB에서 검색 수행
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
            where=where_filter,  # pyright: ignore[reportArgumentType]
            include=["documents", "metadatas", "distances"]
            # distances: 코사인 거리 (0에 가까울수록 유사)
        )

        return results

    def generate_answer(self, query: str, search_results: dict,
                        model_name: str = "llama3.2:3b") -> str:
        """
        검색 결과를 컨텍스트로 LLM에 전달하여 답변을 생성합니다.
        """
        # 검색 결과에서 컨텍스트 구성
        context_parts = []
        for i in range(len(search_results["documents"][0])):
            doc = search_results["documents"][0][i]
            meta = search_results["metadatas"][0][i]
            dist = search_results["distances"][0][i]
            # 코사인 거리 → 코사인 유사도 변환
            similarity = 1 - dist

            context_parts.append(
                f"[문서 {i+1}] (출처: {meta['source']}, "
                f"카테고리: {meta['category']}, "
                f"유사도: {similarity:.4f})\n{doc}"
            )

        context = "\n\n".join(context_parts)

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

        response = ollama.chat(
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
        )

        return response["message"]["content"]

    def show_collection_info(self):
        """컬렉션 정보를 출력합니다."""
        print(f"\n📊 컬렉션 정보:")
        print(f"  - 이름: {self.collection_name}")
        print(f"  - 총 문서 수: {self.collection.count()}")

        # 모든 메타데이터 조회
        all_data = self.collection.get(include=["metadatas"])
        if all_data["metadatas"]:
            categories = set(m["category"] for m in all_data["metadatas"])
            sources = set(m["source"] for m in all_data["metadatas"])
            print(f"  - 카테고리: {', '.join(categories)}")  # pyright: ignore[reportCallIssue, reportArgumentType]
            print(f"  - 소스 파일: {', '.join(sources)}")  # pyright: ignore[reportCallIssue, reportArgumentType]


# ──────────────────────────────────────────────
# 메인 실행
# ──────────────────────────────────────────────
def run_vectorstore_rag():
    """Step 2: 벡터 스토어 기반 RAG 실행"""
    logger.info("🚀 Step 2: ChromaDB 벡터 스토어 활용 RAG 시작")

    # RAG 시스템 초기화
    docs_dir = os.path.join(os.path.dirname(__file__), "sample_docs")
    db_dir = os.path.join(os.path.dirname(__file__), "chroma_db")

    rag = VectorStoreRAG(persist_dir=db_dir)

    # 문서 인덱싱
    rag.load_and_index_documents(docs_dir)
    rag.show_collection_info()

    # 질의응답 루프
    print("\n📌 RAG 질의응답 시작!")
    print("  명령어:")
    print("    - 일반 질문: 그냥 입력")
    print("    - 카테고리 필터: @python, @machine, @deep 접두사 사용")
    print("    - 종료: quit 또는 q")
    print("-" * 60)

    while True:
        query = input("\n❓ 질문을 입력하세요: ").strip()
        if query.lower() in ("quit", "q", "종료"):
            break
        if not query:
            continue

        # 카테고리 필터 처리
        category = None
        if query.startswith("@"):
            parts = query.split(" ", 1)
            if len(parts) == 2:
                category = parts[0][1:]  # @ 제거
                query = parts[1]
                print(f"  🏷️ 카테고리 필터: {category}")

        # 검색
        print("\n🔍 관련 문서 검색 중...")
        results = rag.search(query, top_k=3, category_filter=category)  # pyright: ignore[reportArgumentType]

        if not results["documents"][0]:
            print("  ❌ 관련 문서를 찾을 수 없습니다.")
            continue

        print(f"\n📚 검색 결과 (상위 {len(results['documents'][0])}개):")
        for i in range(len(results["documents"][0])):
            meta = results["metadatas"][0][i]
            dist = results["distances"][0][i]
            similarity = 1 - dist
            print(f"  {i+1}. [{meta['source']}] "
                  f"카테고리: {meta['category']}, "
                  f"유사도: {similarity:.4f}")
            print(f"     {results['documents'][0][i][:80]}...")

        # 답변 생성
        print("\n💬 답변 생성 중...")
        answer = rag.generate_answer(query, results)
        print(f"\n🤖 답변:\n{answer}")
        print("-" * 60)

    print("\n✅ Step 2 완료! 다음은 Step 3에서 대화형 인터페이스를 만들어봅니다.")


if __name__ == "__main__":
    run_vectorstore_rag()
