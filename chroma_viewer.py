import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

"""
============================================================
  ChromaDB 데이터 뷰어
============================================================
  작성일: 2026-03-22
  작성자: Antigravity AI Assistant

  사용법: python chroma_viewer.py

  기능:
    - 컬렉션 목록 조회
    - 컬렉션 내 전체 문서 조회
    - 문서 상세 보기
    - 메타데이터 통계
============================================================
"""

import os
import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection


def print_separator(char: str = "-", length: int = 60):
    print(char * length)


def print_header(title: str):
    print()
    print_separator("=")
    print(f"  {title}")
    print_separator("=")


def view_collections(client: ClientAPI):
    """모든 컬렉션 목록을 출력합니다."""
    print_header("[LIST] 컬렉션 목록")
    collections = client.list_collections()

    if not collections:
        print("  (컬렉션이 없습니다)")
        return []

    print(f"  총 {len(collections)}개 컬렉션\n")
    names = []
    for i, col_obj in enumerate(collections):
        name = col_obj.name if hasattr(col_obj, 'name') else str(col_obj)
        col = client.get_collection(name)
        print(f"  [{i + 1}] {name} -- 문서 {col.count()}개")
        names.append(name)

    return names


def view_documents(collection: Collection, limit: int = 50):
    """컬렉션 내 문서를 테이블 형태로 출력합니다."""
    print_header(f"[DOCS] 컬렉션: {collection.name} (총 {collection.count()}개)")

    data = collection.get(
        include=["documents", "metadatas"],
        limit=limit
    )

    if not data["ids"]:
        print("  (문서가 없습니다)")
        return

    # 메타데이터 키 수집
    meta_keys: list[str] = []
    if data["metadatas"]:
        for meta in data["metadatas"]:
            if meta:
                for key in meta:
                    if key not in meta_keys:
                        meta_keys.append(key)

    # 테이블 헤더
    print(f"\n  {'No':>4} | {'ID':<30} | ", end="")
    for key in meta_keys:
        print(f"{key:<15} | ", end="")
    print("문서 내용 (앞 60자)")
    print("  " + "-" * (55 + 18 * len(meta_keys) + 60))

    # 테이블 데이터
    for i, doc_id in enumerate(data["ids"]):
        doc = data["documents"][i] if data["documents"] else ""
        meta = data["metadatas"][i] if data["metadatas"] else {}

        # 문서 텍스트 정리 (줄바꿈 제거, 길이 제한)
        doc_preview = doc.replace("\n", " ").strip()[:60] if doc else ""

        print(f"  {i + 1:>4} | {doc_id:<30} | ", end="")
        for key in meta_keys:
            val = str(meta.get(key, "")) if meta else ""
            print(f"{val:<15} | ", end="")
        print(doc_preview)

    if collection.count() > limit:
        print(f"\n  [!] {limit}개까지만 표시 (전체: {collection.count()}개)")


def view_statistics(collection: Collection):
    """컬렉션 통계 정보를 출력합니다."""
    print_header(f"[STAT] 통계: {collection.name}")

    data = collection.get(include=["metadatas"])
    if not data["metadatas"]:
        print("  (메타데이터 없음)")
        return

    count = collection.count()
    print(f"  총 문서 수: {count}개\n")

    # 메타데이터별 통계
    meta_keys: list[str] = []
    for meta in data["metadatas"]:
        if meta:
            for key in meta:
                if key not in meta_keys:
                    meta_keys.append(key)

    for key in meta_keys:
        values: dict[str, int] = {}
        for meta in data["metadatas"]:
            if meta and key in meta:
                val = str(meta[key])
                values[val] = values.get(val, 0) + 1

        if len(values) <= 20:  # 고유값이 20개 이하일 때만 상세 출력
            print(f"  [*] {key}:")
            for val, cnt in sorted(values.items()):
                bar = "#" * (cnt * 2)
                print(f"      {val:<20} {cnt:>3}개  {bar}")
            print()


def view_full_document(collection: Collection, doc_index: int):
    """특정 문서의 전체 내용을 출력합니다."""
    data = collection.get(include=["documents", "metadatas"])

    if doc_index < 0 or doc_index >= len(data["ids"]):
        print(f"  [ERR] 잘못된 번호입니다. (1~{len(data['ids'])})")
        return

    doc_id = data["ids"][doc_index]
    doc = data["documents"][doc_index] if data["documents"] else ""
    meta = data["metadatas"][doc_index] if data["metadatas"] else {}

    print_header(f"[DETAIL] 문서 상세: {doc_id}")
    print(f"  메타데이터: {meta}")
    print_separator()
    print(doc)
    print_separator()


def interactive_menu(client: ClientAPI):
    """대화형 메뉴를 실행합니다."""
    current_collection = None

    while True:
        print("\n" + "=" * 60)
        print("  ChromaDB 뷰어 -- 메뉴")
        if current_collection:
            print(f"  현재 컬렉션: {current_collection.name} "
                  f"({current_collection.count()}개 문서)")
        print("=" * 60)
        print("  1. 컬렉션 목록 보기")
        print("  2. 컬렉션 선택")
        print("  3. 문서 목록 보기")
        print("  4. 문서 상세 보기 (번호 입력)")
        print("  5. 통계 보기")
        print("  q. 종료")
        print_separator()

        choice = input("  선택> ").strip()

        if choice == "q":
            print("\n  뷰어를 종료합니다.")
            break
        elif choice == "1":
            view_collections(client)
        elif choice == "2":
            names = view_collections(client)
            if not names:
                continue
            try:
                idx = int(input("\n  컬렉션 번호 입력> ").strip()) - 1
                if 0 <= idx < len(names):
                    current_collection = client.get_collection(names[idx])
                    print(f"\n  [OK] '{current_collection.name}' 선택됨")
                else:
                    print("  [ERR] 잘못된 번호입니다.")
            except ValueError:
                print("  [ERR] 숫자를 입력해 주세요.")
        elif choice == "3":
            if not current_collection:
                print("  [!] 먼저 컬렉션을 선택하세요 (메뉴 2)")
            else:
                view_documents(current_collection)
        elif choice == "4":
            if not current_collection:
                print("  [!] 먼저 컬렉션을 선택하세요 (메뉴 2)")
            else:
                try:
                    idx = int(input("  문서 번호 입력> ").strip()) - 1
                    view_full_document(current_collection, idx)
                except ValueError:
                    print("  [ERR] 숫자를 입력해 주세요.")
        elif choice == "5":
            if not current_collection:
                print("  [!] 먼저 컬렉션을 선택하세요 (메뉴 2)")
            else:
                view_statistics(current_collection)
        else:
            print("  [ERR] 잘못된 입력입니다.")


if __name__ == "__main__":
    db_path = os.path.join(os.path.dirname(__file__), "chroma_db")

    if not os.path.exists(db_path):
        print(f"[ERR] ChromaDB 경로를 찾을 수 없습니다: {db_path}")
        print("      먼저 step2_vectorstore_rag.py를 실행하여 데이터를 생성하세요.")
        exit(1)

    print("[*] ChromaDB 로딩 중...")
    client = chromadb.PersistentClient(path=db_path)
    print(f"[OK] 연결 성공: {db_path}")

    interactive_menu(client)
