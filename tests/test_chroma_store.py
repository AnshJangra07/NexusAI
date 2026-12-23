from langchain_core.documents import Document


def test_in_memory_vector_store_adds_and_retrieves_documents(
    in_memory_vector_store,
) -> None:
    vector_ids = in_memory_vector_store.add_documents(
        [
            Document(
                page_content="Blood pressure care includes regular exercise.",
                metadata={"document_id": "doc-1", "chunk_id": "chunk-1"},
            ),
            Document(
                page_content="A healthy diet supports cardiovascular health.",
                metadata={"document_id": "doc-2", "chunk_id": "chunk-2"},
            ),
        ]
    )

    results = in_memory_vector_store.similarity_search(
        "blood pressure exercise",
        k=1,
    )

    assert len(vector_ids) == 2
    assert len(results) == 1
    assert results[0].metadata["document_id"] == "doc-1"
    assert results[0].metadata["vector_id"] == vector_ids[0]


def test_in_memory_vector_store_filters_and_deletes_vectors(
    in_memory_vector_store,
) -> None:
    vector_ids = in_memory_vector_store.add_documents(
        [
            Document(
                page_content="First document text.",
                metadata={"document_id": "doc-1"},
            ),
            Document(
                page_content="Second document text.",
                metadata={"document_id": "doc-2"},
            ),
        ]
    )

    scoped = in_memory_vector_store.similarity_search(
        "document text",
        document_id="doc-2",
    )
    in_memory_vector_store.delete_chunks([vector_ids[1]])

    assert len(scoped) == 1
    assert scoped[0].metadata["document_id"] == "doc-2"
    assert [document.metadata["document_id"] for document in in_memory_vector_store.documents] == [
        "doc-1"
    ]
