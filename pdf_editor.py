#python3
# -*- coding: utf-8 -*-

import os
import sys
import shutil
from pathlib import Path

import fitz

from include import (
    InputUtils,
    PDFPageManager,
    PDFTextManager,
    PDFImageManager,
)
from include.constants import OUTPUT_SUFFIX, CREATE_DEBUG_IMAGES


class PDFEditor:

    def __init__(self, pdf_path):
        self.pdf_path = pdf_path
        self.pdf_path_obj = Path(pdf_path)

        self.output_path = str(
            self.pdf_path_obj.with_name(
                self.pdf_path_obj.stem + OUTPUT_SUFFIX + ".pdf"
            )
        )
        self.debug_dir = str(
            self.pdf_path_obj.with_name(
                self.pdf_path_obj.stem + "_debug"
            )
        )

        try:
            self.doc = fitz.open(pdf_path)
        except Exception as exc:
            print(f"Cannot open PDF: {exc}")
            sys.exit(1)

        self.original_page_count = len(self.doc)

    def _reset_debug_dir(self):
        try:
            if os.path.isdir(self.debug_dir):
                shutil.rmtree(self.debug_dir)
            os.makedirs(self.debug_dir, exist_ok=True)
            return True
        except Exception as exc:
            print(f"Debug dir error: {exc}")
            return False

    def _cleanup_debug_dir(self):
        try:
            if os.path.isdir(self.debug_dir):
                shutil.rmtree(self.debug_dir)
        except Exception:
            pass

    def run(self):
        print()
        print("=" * 70)
        print("PDF EDITOR")
        print("=" * 70)
        print(f"Pages: {self.original_page_count}")

        # 1) Page deletion
        page_manager = PDFPageManager(self.doc)
        deleted_pages_count = page_manager.interactively_delete()

        # 2) Text operations
        text_manager = PDFTextManager(self.doc)
        text_report = text_manager.interactively_process()

        # 3) Image / logo operations
        if CREATE_DEBUG_IMAGES:
            self._reset_debug_dir()

        image_manager = PDFImageManager(self.doc)
        image_report = image_manager.interactively_process(self.debug_dir)

        # If image_manager produced a new document, use it
        if hasattr(image_manager, "new_doc"):
            self.doc = image_manager.new_doc

        final_page_count = len(self.doc)

        # 4) Save
        self._save()

        # 5) Delete debug folder
        self._cleanup_debug_dir()

        # 6) Report
        self._print_report(
            deleted_pages_count,
            final_page_count,
            text_report,
            image_report,
        )

    def _save(self):
        print()
        print("=" * 70)
        print("SAVING")
        print("=" * 70)
        print(f"Output: {self.output_path}")

        try:
            self.doc.save(
                self.output_path,
                garbage=4,
                deflate=True,
                clean=True,
            )
        except Exception as exc:
            print(f"Save error: {exc}")
            try:
                self.doc.close()
            except Exception:
                pass
            sys.exit(1)

        try:
            self.doc.close()
        except Exception:
            pass

    def _print_report(
        self,
        deleted_pages,
        final_pages,
        text_report,
        image_report,
    ):
        print()
        print("=" * 70)
        print("FINAL REPORT")
        print("=" * 70)

        print()
        print("PAGES")
        print(f"  Original: {self.original_page_count}")
        print(f"  Final:    {final_pages}")
        print(f"  Deleted:  {deleted_pages}")

        print()
        print("TEXT")
        print(f"  Found:      {text_report.get('found', 0)}")
        print(f"  Deleted:    {text_report.get('deleted', 0)}")
        print(f"  Replaced:   {text_report.get('replaced', 0)}")

        print()
        print("IMAGE")
        print(f"  Pages scanned:     {image_report.get('pages_scanned', 0)}")
        print(f"  Pages with match:  {image_report.get('pages_with_matches', 0)}")
        print(f"  Confirmed matches: {image_report.get('matches', 0)}")
        print(f"  Removed:           {image_report.get('removed', 0)}")
        print(f"  Reconstructed:     {image_report.get('reconstructed', 0)}")

        print()
        print("OUTPUT")
        print(f"  {self.output_path}")

        print()
        print("=" * 70)
        print("DONE")
        print("=" * 70)


def main():
    print()
    print("=" * 70)
    print("AUTOMATIC PDF / IMAGE / TEXT EDITOR")
    print("=" * 70)
    print()

    pdf_path = InputUtils.ask_existing_file("Main PDF path: ")
    editor = PDFEditor(pdf_path)
    editor.run()


if __name__ == "__main__":
    main()