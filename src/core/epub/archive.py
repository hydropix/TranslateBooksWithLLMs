"""EPUB archive I/O: extraction, package discovery, spine reading, repackaging.

Everything here works on the extracted book directory and knows nothing
about translation, so the refiner and the RTL pass can share it with the
translation pipeline.
"""

import os
import re
import zipfile
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import unquote

import aiofiles
from lxml import etree

from src.config import NAMESPACES
from src.utils.security import is_within_directory, safe_extract_zip


def extract_epub(input_filepath: str, temp_dir: str,
                 log_callback: Optional[Callable] = None) -> None:
    """Extract the EPUB archive into ``temp_dir``."""
    if log_callback:
        log_callback("epub_extract_start", "Extracting EPUB...")

    with zipfile.ZipFile(input_filepath, 'r') as zip_ref:
        safe_extract_zip(zip_ref, temp_dir)


OPF_MEDIA_TYPE = 'application/oebps-package+xml'
_CONTAINER_NS = 'urn:oasis:names:tc:opendocument:xmlns:container'


def find_opf_file(temp_dir: str) -> Optional[str]:
    """The package document of an extracted EPUB.

    The one ``META-INF/container.xml`` names (``rootfile/@full-path`` of its
    first ``application/oebps-package+xml`` rootfile), as the OCF spec
    requires. Falls back to the first ``*.opf`` in directory walk order when
    the container is missing, unreadable, names no package or names a file
    that does not exist inside the book.
    """
    return opf_from_container(temp_dir) or _first_opf_in_tree(temp_dir)


def opf_from_container(temp_dir: str) -> Optional[str]:
    """The package ``META-INF/container.xml`` names, if it exists in the book."""
    container_path = os.path.join(temp_dir, 'META-INF', 'container.xml')
    if not os.path.isfile(container_path):
        return None
    try:
        parser = etree.XMLParser(recover=True, resolve_entities=False, no_network=True)
        root = etree.parse(container_path, parser).getroot()
    except (etree.XMLSyntaxError, OSError):
        return None
    if root is None:
        return None
    for rootfile in root.iter(f'{{{_CONTAINER_NS}}}rootfile', 'rootfile'):
        if rootfile.get('media-type') != OPF_MEDIA_TYPE:
            continue
        full_path = rootfile.get('full-path')
        if not full_path:
            return None
        candidate = os.path.normpath(os.path.join(temp_dir, unquote(full_path)))
        base = os.path.abspath(temp_dir)
        try:
            inside = os.path.commonpath([base, os.path.abspath(candidate)]) == base
        except ValueError:  # different drives
            inside = False
        return candidate if inside and os.path.isfile(candidate) else None
    return None


def _first_opf_in_tree(temp_dir: str) -> Optional[str]:
    for root_dir, _, files in os.walk(temp_dir):
        for file in files:
            if file.endswith('.opf'):
                return os.path.join(root_dir, file)
    return None


def resolve_content_path(opf_dir: str, content_href: str) -> str:
    """Resolve a manifest href to a filesystem path.

    EPUB hrefs are URLs: spaces and non-ASCII characters are commonly
    percent-encoded ("Chapter%201.xhtml"). They must be unquoted before
    joining, otherwise the file is reported missing and ships untranslated.
    """
    return os.path.normpath(os.path.join(opf_dir, unquote(content_href)))


def content_files_from_spine(spine: etree._Element, manifest: etree._Element) -> List[str]:
    """XHTML/HTML hrefs of the spine, in reading order."""
    content_files = []
    for itemref in spine.findall('.//opf:itemref', namespaces=NAMESPACES):
        idref = itemref.get('idref')
        item = manifest.find(f'.//opf:item[@id="{idref}"]', namespaces=NAMESPACES)
        if item is not None:
            media_type = item.get('media-type')
            href = item.get('href')
            if media_type in ['application/xhtml+xml', 'text/html'] and href:
                content_files.append(href)
    return content_files


def parse_epub_manifest(temp_dir: str, log_callback: Optional[Callable] = None) -> Dict[str, Any]:
    """Parse the OPF package of an extracted EPUB.

    Returns:
        Dictionary with keys: opf_path, opf_tree, opf_dir, content_files
    """
    opf_path = find_opf_file(temp_dir)
    if not opf_path:
        raise FileNotFoundError("CRITICAL ERROR: content.opf not found in EPUB.")

    opf_tree = etree.parse(opf_path)
    opf_root = opf_tree.getroot()
    opf_dir = os.path.dirname(opf_path)

    manifest = opf_root.find('.//opf:manifest', namespaces=NAMESPACES)
    spine = opf_root.find('.//opf:spine', namespaces=NAMESPACES)
    if manifest is None or spine is None:
        raise ValueError("CRITICAL ERROR: manifest or spine missing in EPUB.")

    content_files = content_files_from_spine(spine, manifest)

    # Manifest hrefs are attacker-controlled, like archive entry names: an
    # absolute href or one climbing out with '../' would make the engine read
    # a host file and write its "translation" back in place. Only documents
    # inside the extracted book are translated.
    contained = []
    for href in content_files:
        if is_within_directory(resolve_content_path(opf_dir, href), temp_dir):
            contained.append(href)
        elif log_callback:
            log_callback("epub_href_outside_book",
                         f"Skipping manifest item outside the book: {href!r}")
    content_files = contained

    if log_callback:
        log_callback("epub_files_found", f"Found {len(content_files)} content files to translate.")

    return {
        'opf_path': opf_path,
        'opf_tree': opf_tree,
        'opf_dir': opf_dir,
        'content_files': content_files
    }


def parse_xhtml(content: str) -> etree._Element:
    """Parse XHTML text the way every book-level reader does (recovering)."""
    parser = etree.XMLParser(encoding='utf-8', recover=True, remove_blank_text=False)
    return etree.fromstring(content.encode('utf-8'), parser)


_DECLARED_ENCODING = re.compile(
    rb'(?:<\?xml[^>]*?\bencoding|<meta[^>]*?\bcharset)\s*=\s*["\']?\s*([A-Za-z0-9._:-]+)',
    re.IGNORECASE)
# Browsers read these labels as Windows-1252, and so do the files' authors.
_LATIN_1_LABELS = frozenset({'iso-8859-1', 'iso8859-1', 'latin-1', 'latin1', 'us-ascii', 'ascii'})


def decode_xhtml(data: bytes) -> str:
    """Decode a book document: byte order mark, UTF-8, then its own declaration.

    UTF-8 goes first because a file that decodes as UTF-8 is UTF-8, whatever a
    stale header says, while a single-byte encoding decodes anything. Raises
    UnicodeDecodeError when nothing fits: no guess, the file is reported.
    """
    if data.startswith((b'\xff\xfe', b'\xfe\xff')):
        text = data.decode('utf-16')
    else:
        declared = _DECLARED_ENCODING.search(data[:2048])
        label = declared.group(1).decode('ascii').lower() if declared else ''
        try:
            if label.startswith('iso-2022'):  # made of ASCII bytes: valid UTF-8 too
                text = data.decode(label)
            else:
                text = data.decode('utf-8-sig')
        except UnicodeDecodeError as error:
            if not label or label.replace('_', '-') in ('utf-8', 'utf8'):
                raise
            try:
                text = data.decode('cp1252' if label in _LATIN_1_LABELS else label)
            except LookupError:  # unknown encoding name
                raise error
            # The document is written back in UTF-8.
            text = re.sub(rf'(charset\s*=\s*["\']?\s*){re.escape(label)}', r'\1utf-8', text,
                          count=1, flags=re.IGNORECASE)
    return text.replace('\r\n', '\n').replace('\r', '\n')


async def read_text(file_path: str) -> str:
    async with aiofiles.open(file_path, 'rb') as f:
        return decode_xhtml(await f.read())


def serialize_xhtml(doc_root: etree._Element) -> bytes:
    return etree.tostring(doc_root, encoding='utf-8', xml_declaration=True,
                          pretty_print=True, method='xml')


def repackage_epub(
    temp_dir: str,
    output_filepath: str,
    log_callback: Optional[Callable] = None,
) -> None:
    """Zip the extracted book back into an EPUB (``mimetype`` first, stored)."""
    with zipfile.ZipFile(output_filepath, 'w', zipfile.ZIP_DEFLATED) as epub_zip:
        mimetype_path = os.path.join(temp_dir, 'mimetype')
        if os.path.exists(mimetype_path):
            epub_zip.write(mimetype_path, 'mimetype', compress_type=zipfile.ZIP_STORED)

        for root_path, _, files in os.walk(temp_dir):
            for file_item in files:
                if file_item != 'mimetype':
                    file_path_abs = os.path.join(root_path, file_item)
                    arcname = os.path.relpath(file_path_abs, temp_dir)
                    epub_zip.write(file_path_abs, arcname)
