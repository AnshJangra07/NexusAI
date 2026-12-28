"""Use raw source offsets for labels and normalized text for new chunk layouts."""
from collections import defaultdict


def compact(s):
    return "".join(s.split())


class SourceMap:
    """One coordinate space per benchmark document. Never fill unobserved gaps."""

    def __init__(self, rows):
        self.parts = defaultdict(list)
        self.by_id = {}
        for row in sorted(rows, key=lambda r: (r["document_id"], r["start_index"])):
            doc, text, start = row["document_id"], row["content"], row["start_index"]
            if row.get("page_id") is not None or row.get("page_number") is not None:
                raise ValueError("Only single-text benchmark documents are supported")
            if type(start) is not int or start < 0 or not text.strip():
                raise ValueError("Invalid offset or empty text")
            parts = self.parts[doc]
            if not parts or start > parts[-1][0] + len(parts[-1][1]):
                parts.append((start, text))
            else:
                base, existing = parts[-1]
                overlap = existing[start-base:][:len(text)]
                if not text.startswith(overlap):
                    raise ValueError(f"Conflicting source text for {doc} at {start}")
                parts[-1] = (base, existing + text[len(overlap):])
            if row.get("chunk_id"):
                self.by_id[doc, row["chunk_id"]] = (start, text)

    def locate(self, doc, start, text):
        for base, raw in self.parts[doc]:
            if base <= start and raw.startswith(text, start-base):
                return base, len(compact(raw[:start-base])), len(compact(text))
        raise ValueError(f"Invalid anchor for {doc} at {start}")

    def ranges(self, chunks):
        spans = defaultdict(list)
        for chunk in chunks:
            doc = chunk["document_id"]
            if doc not in self.parts:
                continue
            text = compact(chunk["content"])
            if not text:
                raise ValueError("Empty retrieved text")
            original = self.by_id.get((doc, chunk.get("chunk_id")))
            if original and compact(original[1]) == text:
                matches = [self.locate(doc, *original)]
            else:
                matches = []
                for base, raw in self.parts[doc]:
                    stream = compact(raw)
                    pos = stream.find(text)
                    if pos >= 0:
                        matches.append((base, pos, len(text)))
                        if stream.find(text, pos+1) >= 0:
                            raise ValueError(f"Ambiguous alignment in {doc}")
                if len(matches) != 1:
                    raise ValueError(f"Cannot uniquely align chunk in {doc}. Check source gaps or version.")
            base, pos, length = matches[0]
            spans[doc, base].append((pos, pos+length))
        return spans

    def covers(self, span, ranges):
        doc = span["document_id"]
        base, cursor, size = self.locate(doc, span["start"], span["quote"])
        end = cursor + size
        for left, right in sorted(ranges[doc, base]):
            if left > cursor:
                break
            cursor = max(cursor, right)
        return cursor >= end
