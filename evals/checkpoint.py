
import hashlib
import json
import os

from pathlib import Path


def create_fingerprint(config: dict) -> str:

   content = json.dumps(
      config,
      sort_keys=True,
      ensure_ascii=False,
   )

   return hashlib.sha256(
      content.encode("utf-8")
   ).hexdigest()


def file_hash(path: Path) -> str:

   return hashlib.sha256(
      path.read_bytes()
   ).hexdigest()


class EvaluationCheckpoint:

   def __init__(
      self,
      path: Path,
      fingerprint: str,
   ):

      self.path = path
      self.fingerprint = fingerprint
      self.records = {}

      self.path.parent.mkdir(
         parents=True,
         exist_ok=True,
      )

      self._load()

   def _load(self):

      if not self.path.exists():
         return

      lines = self.path.read_bytes().splitlines(
         keepends=True
      )

      valid_size = 0

      for index, line in enumerate(lines):

         try:
               record = json.loads(line)

         except (json.JSONDecodeError, UnicodeDecodeError):

               if index != len(lines) - 1:
                  raise

               # Recover from an interrupted final write.
               with self.path.open("r+b") as file:
                  file.truncate(valid_size)

               break

         if record["fingerprint"] != self.fingerprint:
               raise ValueError(
                  "Checkpoint configuration mismatch. "
                  "Use a different checkpoint file."
               )

         key = (
               record["question_id"],
               record["metric"],
         )

         self.records[key] = record
         valid_size += len(line)

   def is_completed(
      self,
      question_id: str,
      metric: str,
   ) -> bool:

      record = self.records.get(
         (question_id, metric)
      )

      return (
         record is not None
         and record["status"] == "completed"
      )

   def save(self, record: dict):

      record = {
         **record,
         "fingerprint": self.fingerprint,
      }

      with self.path.open(
         "a",
         encoding="utf-8",
      ) as file:

         file.write(
               json.dumps(
                  record,
                  ensure_ascii=False,
               ) + "\n"
         )

         file.flush()
         os.fsync(file.fileno())

      key = (
         record["question_id"],
         record["metric"],
      )

      self.records[key] = record

   def get_records(self):

      return list(self.records.values())
