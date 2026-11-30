"""Build a page-ordered Markdown reader, extracting exact embedded pictures.

AnyDoc's raw output is preserved separately. Office AlternateContent is read
from one branch to avoid duplicated notes. This local extraction sends no data.
"""
import argparse
import copy
import hashlib
import json
import posixpath
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

NS = {'p': 'http://schemas.openxmlformats.org/presentationml/2006/main',
      'a': 'http://schemas.openxmlformats.org/drawingml/2006/main',
      'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships',
      'mc': 'http://schemas.openxmlformats.org/markup-compatibility/2006',
      'm': 'http://schemas.openxmlformats.org/officeDocument/2006/math'}


def single_branch(root):
    root = copy.deepcopy(root)
    for parent in root.iter():
        for child in list(parent):
            if child.tag == '{' + NS['mc'] + '}AlternateContent':
                selected = child.find('mc:Choice', NS)
                if selected is None:
                    selected = child.find('mc:Fallback', NS)
                index = list(parent).index(child)
                parent.remove(child)
                if selected is not None:
                    for offset, element in enumerate(selected):
                        parent.insert(index + offset, copy.deepcopy(element))
    return root


def math_text(node):
    """Preserve common Office Math structures as LaTeX; ignore properties."""
    tag = node.tag.rsplit('}', 1)[-1]
    if tag.endswith('Pr'):
        return ''
    def sub(name):
        child = node.find('m:' + name, NS)
        return math_text(child) if child is not None else ''
    if tag == 'f':
        return r'\frac{' + sub('num') + '}{' + sub('den') + '}'
    if tag in ('sSup', 'sSub', 'sSubSup'):
        result = '{' + sub('e') + '}'
        if tag != 'sSup':
            result += '_{' + sub('sub') + '}'
        if tag != 'sSub':
            result += '^{' + sub('sup') + '}'
        return result
    if tag == 'rad':
        return r'\sqrt{' + sub('e') + '}'
    if tag == 'd':
        props = node.find('m:dPr', NS)
        delimiters = {'begChr': '(', 'endChr': ')', 'sepChr': ','}
        if props is not None:
            for name in delimiters:
                prop = props.find('m:' + name, NS)
                if prop is not None:
                    delimiters[name] = prop.attrib.get('{' + NS['m'] + '}val', delimiters[name])
        content = delimiters['sepChr'].join(math_text(e) for e in node.findall('m:e', NS))
        return delimiters['begChr'] + content + delimiters['endChr']
    if tag == 't':
        return node.text or ''
    return ''.join(math_text(x) for x in node)


def paragraph(node):
    parts = []
    for child in node:
        tag = child.tag.rsplit('}', 1)[-1]
        if tag in ('oMath', 'oMathPara'):
            parts.append('$' + math_text(child) + '$')
        elif tag == 'br':
            parts.append('  \n')
        elif tag not in ('pPr', 'endParaRPr'):
            # Inline shape text can contain an Office Math object inside a run.
            for x in child:
                x_tag = x.tag.rsplit('}', 1)[-1]
                if x_tag == 't':
                    parts.append(x.text or '')
                elif x_tag in ('oMath', 'oMathPara'):
                    parts.append('$' + math_text(x) + '$')
    return ''.join(parts).strip()


def extract(source, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    assets = output.parent / 'assets'
    assets.mkdir(exist_ok=True)
    records, lines = [], ['# RL与PPO课堂材料', '', '本文件按PPT实际页序提取，包含页面文字、原图与讲稿。原稿观点原样保留，概念勘误见配套实现说明。', '']
    with ZipFile(source) as z:
        presentation_rels = {x.attrib['Id']: posixpath.normpath(posixpath.join('ppt', x.attrib['Target']))
                             for x in ET.fromstring(z.read('ppt/_rels/presentation.xml.rels'))}
        slides = ET.fromstring(z.read('ppt/presentation.xml')).findall('p:sldIdLst/p:sldId', NS)
        for i, ref in enumerate(slides, 1):
            part = presentation_rels[ref.attrib['{' + NS['r'] + '}id']]
            root = single_branch(ET.fromstring(z.read(part)))
            relpath = posixpath.join(posixpath.dirname(part), '_rels', posixpath.basename(part) + '.rels')
            rels = ET.fromstring(z.read(relpath))
            relmap = {r.attrib['Id']: posixpath.normpath(posixpath.join(posixpath.dirname(part), r.attrib['Target'])) for r in rels}
            text = [paragraph(par) for par in root.findall('.//a:p', NS)]
            text = [t for t in text if t]
            lines += [f'## 第{i}页', '', '### 页面文字', '']
            lines += [t + '\n' for t in text]
            image_records = []
            for j, pic in enumerate(root.findall('.//p:pic', NS), 1):
                blip = pic.find('.//a:blip', NS)
                if blip is None:
                    continue
                embed = blip.attrib.get('{' + NS['r'] + '}embed')
                if not embed:
                    continue
                target = relmap[embed]
                data = z.read(target)
                name = f'slide_{i:02d}_image_{j:02d}' + Path(target).suffix
                (assets / name).write_bytes(data)
                lines += [f'![第{i}页原图{j}](assets/{name})', '']
                image_records.append({'file': 'assets/' + name, 'sha256': hashlib.sha256(data).hexdigest()})
            note_paragraphs = []
            for rel in rels:
                if rel.attrib['Type'].endswith('/notesSlide'):
                    nr = single_branch(ET.fromstring(z.read(relmap[rel.attrib['Id']])))
                    for sp in nr.findall('.//p:sp', NS):
                        if any(ph.attrib.get('type') == 'body' for ph in sp.findall('.//p:ph', NS)):
                            note_paragraphs += [paragraph(par) for par in sp.findall('p:txBody/a:p', NS) if paragraph(par)]
            lines += ['### 讲稿', ''] + [t + '\n' for t in note_paragraphs]
            records.append({'page': i, 'text': text, 'notes': note_paragraphs, 'images': image_records})
    output.write_text('\n'.join(lines), encoding='utf-8')
    metadata = {'source': source.name, 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                'slide_count': len(records), 'image_count': sum(len(p['images']) for p in records), 'pages': records}
    output.with_suffix('.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: metadata[k] for k in ['slide_count', 'image_count', 'source_sha256']}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('-o', '--output', type=Path, required=True)
    args = parser.parse_args()
    extract(args.source, args.output)
