import fitz
from .input_utils import InputUtils


class PDFTextManager:

    def __init__(self, doc):
        self.doc = doc
        self.report = {"found": 0, "deleted": 0, "replaced": 0}

    def _collect_texts(self):
        print()
        print("=" * 60)
        print("TEXTS TO DELETE")
        print("=" * 60)
        print("One string per line. Empty line = finish.")
        texts = []
        while True:
            try:
                v = input("Text: ")
            except (EOFError, KeyboardInterrupt):
                break
            if not v:
                break
            texts.append(v)
        return texts

    def _collect_replacements(self, texts):
        print()
        print("=" * 60)
        print("TEXT REPLACEMENTS")
        print("=" * 60)
        repl = {}
        for t in texts:
            print(f'Original: "{t}"')
            try:
                r = input("Replacement: ")
            except (EOFError, KeyboardInterrupt):
                r = ""
            repl[t] = r
        return repl

    def _process(self, texts, replacements):
        targets = []

        for page_index in range(len(self.doc)):
            page = self.doc[page_index]
            for text in texts:
                try:
                    rects = page.search_for(text)
                except Exception:
                    rects = []
                if not rects:
                    continue
                print(
                    f'Page {page_index + 1}: "{text}" '
                    f'-> {len(rects)} occurrence(s)'
                )
                self.report["found"] += len(rects)
                r = replacements.get(text, "")
                for rect in rects:
                    targets.append({
                        "page": page_index,
                        "rect": fitz.Rect(rect),
                        "replacement": r,
                    })

        if not targets:
            return

        by_page = {}
        for t in targets:
            by_page.setdefault(t["page"], []).append(t["rect"])

        for pi, rects in by_page.items():
            page = self.doc[pi]
            for r in rects:
                page.add_redact_annot(r, fill=(1, 1, 1))
                self.report["deleted"] += 1
            page.apply_redactions()

        for t in targets:
            if not t["replacement"]:
                continue
            page = self.doc[t["page"]]
            rect = t["rect"]
            fs = max(6, min(72, rect.height * 0.85))
            try:
                res = page.insert_textbox(
                    rect,
                    t["replacement"],
                    fontname="helv",
                    fontsize=fs,
                    color=(0, 0, 0),
                    align=fitz.TEXT_ALIGN_LEFT,
                    overlay=True,
                )
                if res >= 0:
                    self.report["replaced"] += 1
            except Exception as e:
                print(f"Replacement error: {e}")

    def interactively_process(self):
        if not InputUtils.ask_yes_no("Delete any text?"):
            return self.report
        texts = self._collect_texts()
        if not texts:
            return self.report
        if InputUtils.ask_yes_no("Replace any text?"):
            repl = self._collect_replacements(texts)
        else:
            repl = {t: "" for t in texts}
        self._process(texts, repl)
        return self.report