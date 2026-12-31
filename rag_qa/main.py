from rag_qa.core.rag_system import RAGSystem


if __name__ == "__main__":
    print("===== 问答系统启动 | exit退出 =====")
    rag = RAGSystem()
    while True:
        q = input("请输入问题：").strip()
        if q.lower() == "exit":
            break
        subj = input("学科名称(回车不限定)：").strip() or None

        print("✅ 答案：", end="")
        for chunk in rag.generate_answers(q, subj):
            print(chunk, end="", flush=True)
        print("\n")