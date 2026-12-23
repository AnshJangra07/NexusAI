from backend.app.ingestion.loaders.pdf_loader import PDFDocumentLoader


def test_pdf_loader_extracts_pages_and_metadata(sample_pdf) -> None:
    pages = PDFDocumentLoader().load(sample_pdf)

    assert len(pages) == 2
    assert pages[0].metadata["filename"] == "sample.pdf"
    assert pages[0].metadata["page_number"] == 1
    assert pages[1].metadata["page_number"] == 2
    assert pages[0].metadata["total_pages"] == 2
    assert "deterministic sample document" in pages[0].page_content


def test_pdf_loader_directory_reports_loaded_sources(
    sample_pdf,
) -> None:
    result = PDFDocumentLoader().load_directory(sample_pdf.parent)

    assert result.loaded_sources == [str(sample_pdf.resolve())]
    assert len(result.documents) == 2
    assert result.failures == []
