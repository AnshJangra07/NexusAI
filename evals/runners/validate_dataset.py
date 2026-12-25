
from collections import Counter

from evals.config import build_read_only_retrieval_service
from evals.dataset import load_dataset


def main():

   questions = load_dataset()

   service = build_read_only_retrieval_service()
   store = service.vector_store

   client = store._client
   collection = store.collection_name

   indexed_doc_ids = set()
   chunk_count = 0
   offset = None

   # Read existing Qdrant metadata.
   # No embedding generation or ingestion.
   while True:

      points, offset = client.scroll(
         collection_name=collection,
         limit=500,
         offset=offset,
         with_payload=True,
         with_vectors=False,
      )

      for point in points:

         metadata = (point.payload or {}).get(
               "metadata", {}
         )

         document_id = metadata.get("document_id")

         if document_id:
               indexed_doc_ids.add(str(document_id))

         chunk_count += 1

      if offset is None:
         break

   stats = Counter()
   missing_questions = []

   for question in questions:

      stats["total"] += 1

      if question.question_type == "info_not_found":
         stats["unanswerable"] += 1
         continue

      expected = set(question.relevant_document_ids)

      if not expected:
         stats["no_gold_documents"] += 1
         continue

      missing = expected - indexed_doc_ids

      if not missing:
         stats["fully_covered"] += 1

      else:
         stats["missing_documents"] += 1

         missing_questions.append({
               "question_id": question.question_id,
               "missing_ids": sorted(missing),
         })

   print("\nDATASET VALIDATION")
   print("=" * 50)

   print(f"Indexed chunks: {chunk_count}")
   print(f"Unique indexed documents: {len(indexed_doc_ids)}")
   print(f"Total questions: {stats['total']}")
   print(f"Fully covered: {stats['fully_covered']}")
   print(f"Unanswerable: {stats['unanswerable']}")
   print(f"No gold documents: {stats['no_gold_documents']}")
   print(f"Missing documents: {stats['missing_documents']}")

   if missing_questions:

      print("\nQUESTIONS WITH MISSING DOCUMENTS")

      for item in missing_questions:
         print(item)

      raise SystemExit(1)

   print("\nDataset coverage validation passed.")


if __name__ == "__main__":
   main()
