"""Run python examples/read_documents.py /absolute/path/to/reports after installing lumen[docs].

Choose a trusted POSIX directory without links. The library skips links and special
files and refuses collections over 10 PDFs or 10 MiB. It parses one page at a time
(up to 500 pages per PDF, 50,000 characters and 60 seconds per page). The parser
runs locally in a separate process, not a sandbox for hostile files.
"""

import asyncio
import sys

from lumen.documents import DocumentError, DocumentLibrary


async def main(root):
    with DocumentLibrary.from_folder(root) as library:
        for document in await library.list():
            try:
                page = await library.read(document.document_id, page=1)
            except DocumentError as exc:
                print(document.title, exc.code, exc)
                continue
            print(document.title, page.status, page.text[:300])
            start = page.text.find('28.4')
            if start >= 0:
                anchor = page.resolve('28.4', start=start)
                print(anchor.page, anchor.start, anchor.end, anchor.quads)


if __name__ == '__main__':
    asyncio.run(main(sys.argv[1]))
