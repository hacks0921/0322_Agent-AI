import sys
import logging
import os

# 신입사원 가이드: 
# 로깅(Logging)은 프로그램이 실행되는 동안 어떤 일이 일어나는지 기록하는 과정입니다.
# 여기서는 터미널에 실시간으로 진행 상황을 보여주는 역할을 합니다.
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

def print_banner():
    """배너를 출력하여 프로그램 시작을 알립니다."""
    print("\n" + "=" * 60)
    print("      🚀 RAG(Retrieval-Augmented Generation) 학습 예제")
    print("      작성일: 2026-03-22 | 작성자: Antigravity AI")
    print("=" * 60 + "\n")

def print_menu():
    """사용자가 선택할 수 있는 학습 단계 메뉴를 보여줍니다."""
    menu = """
[1] Step 1: 기본 RAG (Simple RAG)
    - 외부 라이브러리 없이 RAG의 원리를 이해합니다.
    - 문서 로드, 벡터화, 유사도 계산의 수동 구현.

[2] Step 2: 벡터 스토어 활용 (Vector Store RAG)
    - ChromaDB를 사용하여 데이터를 영구적으로 저장하고 검색합니다.
    - 실제 프로젝트에서 가장 많이 쓰이는 방식입니다.

[3] Step 3: 대화형 챗봇 (Chat RAG with UI)
    - Gradio 웹 인터페이스를 통해 AI와 직접 대화합니다.
    - 대화의 맥락(History)을 유지하는 고급 RAG입니다.

[q] 프로그램 종료
    """
    print(menu)

def main():
    """프로젝트의 메인 진입점입니다."""
    print_banner()
    logger.info("RAG 학습 프로그램을 시작합니다.")
    
    while True:
        print_menu()
        choice = input("👉 선택 (1/2/3/q): ").strip().lower()

        if choice == "1":
            print("\n" + "─" * 60)
            logger.info("Step 1 실행을 준비합니다...")
            from step1_basic_rag import run_basic_rag
            run_basic_rag()
            print("─" * 60)

        elif choice == "2":
            print("\n" + "─" * 60)
            logger.info("Step 2 실행을 준비합니다...")
            # 수정: 파일명 step2_vectorstore_rag.py에 맞춤
            from step2_vectorstore_rag import run_vectorstore_rag
            run_vectorstore_rag()
            print("─" * 60)

        elif choice == "3":
            print("\n" + "─" * 60)
            logger.info("Step 3 실행을 준비합니다 (Gradio 서버 로드 중)...")
            from step3_chat_rag import run_chat_rag
            run_chat_rag()
            print("─" * 60)

        elif choice in ("q", "quit", "종료"):
            logger.info("프로그램을 종료합니다. 수고하셨습니다!")
            break

        else:
            print("\n⚠️ 올바른 메뉴 번호를 선택해 주세요 (1, 2, 3 또는 q).")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 사용자에 의해 중단되었습니다.")
        sys.exit(0)


if __name__ == "__main__":
    main()
