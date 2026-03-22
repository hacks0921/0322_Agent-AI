# 🚀 로컬 RAG 시스템 학습 프로젝트

이 프로젝트는 신입 개발자가 **RAG(Retrieval-Augmented Generation, 검색 증강 생성)**의 핵심 원리를 단계별로 실습하며 익힐 수 있도록 설계되었습니다. 외부 API 키 없이 **Ollama**를 사용하여 로컬 환경에서 모든 실습이 가능합니다.

## 📌 프로젝트 목표
- RAG의 전체 파이프라인(Load -> Split -> Embed -> Store -> Retrieve -> Generate)을 이해합니다.
- 벡터 데이터베이스(ChromaDB)의 역할과 사용법을 익힙니다.
- Gradio를 활용하여 실제 대화형 AI 인터페이스를 구축합니다.

## 🛠️ 기술 스택
- **LLM**: Ollama (`llama3.2:3b`)
- **Embedding**: Sentence-Transformers (`paraphrase-multilingual-MiniLM-L12-v2`)
- **Vector DB**: ChromaDB
- **UI**: Gradio 6.0
- **Language**: Python 3.10+

## 📂 프로젝트 구조

### [Step 1] 기초 RAG (`step1_basic_rag.py`)
- **학습 내용**: RAG의 가장 기본적인 흐름을 코드로 구현합니다.
- **주요 로직**: 텍스트 파일 읽기 -> 간단한 검색 -> LLM 답변 생성.

### [Step 2] 벡터 스토어 도입 (`step2_vectorstore_rag.py`)
- **학습 내용**: 대량의 데이터를 효율적으로 관리하기 위한 벡터 데이터베이스를 사용합니다.
- **주요 로직**: ChromaDB를 사용한 문서 인덱싱 및 유사도 기반 검색.

### [Step 3] 대화형 RAG UI (`step3_chat_rag.py`)
- **학습 내용**: 사용자 친화적인 웹 인터페이스와 대화 문맥(History) 유지 기능을 추가합니다.
- **주요 로직**: Gradio 기반 UI, 답변 스트리밍, 다국어 임베딩 최적화.

## 🚀 시작하기

### 1. 필수 프로그램 설치
- [Ollama](https://ollama.com/) 설치 후 모델 다운로드:
  ```bash
  ollama run llama3.2:3b
  ```

### 2. Python 라이브러리 설치
```bash
pip install ollama chromadb sentence-transformers gradio
```

### 3. 프로젝트 실행
메인 메뉴를 통해 원하는 단계를 선택하여 실행할 수 있습니다.
```bash
python main.py
```

## 💡 주요 해결 사례 (Knowledge Share)
- **IndexError 현상**: `sentence_transformers`의 버전별 `encode` 호출 방식 차이로 인한 오류를 해결하기 위해 단일 문자열 처리 및 numpy 평탄화 로직을 적용했습니다.
- **Gradio 6.0 호환성**: 최신 버전의 Multi-modal 메시지 형식을 처리하기 위해 `_get_text` 헬퍼 함수를 사용하여 안정성을 확보했습니다.
- **한국어 검색 품질**: 영어 전용 모델 대신 `paraphrase-multilingual` 다국어 모델을 사용하여 한국어 검색 정확도를 높였습니다.
