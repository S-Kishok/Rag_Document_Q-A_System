from loader import load_documents
from chunker import split_documents
from vectorstore import create_vectorstore
from rag_pipeline import build_qa_chain


def main():
    print("Loading documents...")
    documents = load_documents()

    print("Splitting documents...")
    chunks = split_documents(documents)

    print("Creating vectorstore...")
    vectorstore = create_vectorstore(chunks)

    print("Building RAG pipeline...")
    qa_chain = build_qa_chain(vectorstore)

    while True:
        query = input("\nAsk a question (type 'exit' to quit): ")

        if query.lower() == "exit":
            break

        response = qa_chain.invoke({"input": query})
        print("\nBot:", response["answer"])


if __name__ == "__main__":
    main()
