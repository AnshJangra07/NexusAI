from collections.abc import Sequence

from langchain_core.documents import Document


def _chunk_key(document: Document) -> tuple[str, ...] | None:
   """Identify the same indexed chunk across retrieval queries."""

   metadata = document.metadata

   document_id = metadata.get("document_id")
   chunk_id = metadata.get("chunk_id")

   if chunk_id:
      return (
         "chunk",
         str(document_id or ""),
         str(chunk_id),
      )

   if document.id:
      return ("document_object", str(document.id))

   return None


def reciprocal_rank_fusion(
   ranked_lists: Sequence[Sequence[Document]],
   *,
   rank_constant: int = 60,
) -> list[Document]:
   """Fuse ranked chunk lists using reciprocal rank fusion."""

   if rank_constant < 1:
      raise ValueError("rank_constant must be positive.")

   scores: dict[tuple[str, ...], float] = {}
   documents: dict[tuple[str, ...], Document] = {}

   for list_index, ranked_documents in enumerate(ranked_lists):

      seen: set[tuple[str, ...]] = set()

      for rank, document in enumerate(
         ranked_documents,
         start=1,
      ):

         key = _chunk_key(document)

         if key is None:
               key = (
                  "unidentified",
                  str(list_index),
                  str(rank),
               )

         if key in seen:
               continue

         seen.add(key)

         documents.setdefault(key, document)

         scores[key] = (
               scores.get(key, 0.0)
               + 1.0 / (rank_constant + rank)
         )

   ranked_keys = sorted(
      scores,
      key=scores.__getitem__,
      reverse=True,
   )

   return [
      documents[key]
      for key in ranked_keys
   ]