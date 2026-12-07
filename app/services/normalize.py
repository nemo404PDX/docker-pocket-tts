"""
TTS-specific normalization and segmentation helpers.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from app.services.preprocess import TextPreprocessor, expand_ip_addresses

# Child of the 'PocketTTS' base logger (configured by setup_logging). Uses stdlib
# logging directly — importing app.logging_config here would cycle (logging_config →
# config → normalize).
logger = logging.getLogger('PocketTTS.normalize')

StageName = Literal[
    'sanitize',
    'emojiExpansion',
    'markdownCleanup',
    'numberNorm',
    'whitespaceCleanup',
]

EmojiHandling = Literal['strip', 'describe', 'keep']
SegmentationMode = Literal['none', 'paragraph', 'sentence']

DEFAULT_CODE_BLOCK_PHRASE = ', see the code in the conversation history,'
# pocket-tts generates one chunk per segment and caps each at MAX_TOKEN_PER_CHUNK
# (50 tokens). Past that limit the model stops emitting EOS cleanly and starts
# looping tail words ("side by side by side"). Calibrated against the English
# sentencepiece tokenizer: prose runs ~2.8-3.2 chars/token, so 130 chars keeps a
# segment at roughly 45 tokens or fewer even in token-dense text (acronym
# expansions like "H T T P S" are denser still). _split_long_segment additionally
# prefers weak-punctuation breaks so most long clauses split well under this cap.
MAX_SEGMENT_CHARS = 130
# Hard per-segment token cap. pocket-tts generates one chunk per segment and caps each at
# MAX_TOKEN_PER_CHUNK (50 tokens in text_chunking.py); past that the model stops emitting
# EOS cleanly and loops tail words ("side by side by side"). Character counts are only a
# proxy — hash-dense or acronym-heavy text can exceed 50 tokens well under 130 chars — so
# _normalize_segments applies this cap with the real sentencepiece tokenizer as a final
# pass. Set to 0 to disable (falls back to the character cap alone).
MAX_SEGMENT_TOKENS = int(os.environ.get('POCKET_TTS_MAX_SEGMENT_TOKENS', '50')) or None
PATH_DOT_TOKEN = '\x02PD\x03'
# Weak punctuation used to break long clauses at natural pause points, mirroring
# pocket-tts's own fallback split set (`,;:`) in text_chunking.split_into_best_sentences.
_WEAK_PUNCT = ',;:'

_CODE_BLOCK_RE = re.compile(r'```[\s\S]*?```')
_INLINE_CODE_RE = re.compile(r'`([^`]+)`')
_JOINED_SENTENCE_RE = re.compile(r'(?<=[A-Za-z]{2})\.(?=(?:Okay|Next|Now|Then|However|Therefore|Meanwhile|The|This|That)\b)')
_IMAGE_RE = re.compile(r'!\[.*?\]\(.*?\)')
_LINK_RE = re.compile(r'\[([^\]]+)\]\([^)]*\)')
_HEADING_RE = re.compile(r'^#{1,6}\s+', re.MULTILINE)
_HR_RE = re.compile(r'^[-*_]{3,}\s*$', re.MULTILINE)
_BOLD_ITALIC_RE = re.compile(r'\*{3}([^*]+)\*{3}')
_BOLD_RE = re.compile(r'\*{2}([^*]+)\*{2}')
_ITALIC_STAR_RE = re.compile(r'\*([^*]+)\*')
_BOLD_UNDERSCORE_RE = re.compile(r'_{2}([^_]+)_{2}')
_ITALIC_UNDERSCORE_RE = re.compile(r'_([^_]+)_')
_BLOCKQUOTE_RE = re.compile(r'^>\s+', re.MULTILINE)
_UNORDERED_LIST_RE = re.compile(r'^[-*+]\s+', re.MULTILINE)
_ORDERED_LIST_RE = re.compile(r'^\d+\.\s+', re.MULTILINE)
# Multiline tables: each row on its own line (starts with |, contains |)
_TABLE_MULTILINE_RE = re.compile(r'^(?:\|.*\|\s*\n?)+', re.MULTILINE)

# Single-line tables: all rows concatenated without newlines
# Pattern: | col | col | |---|---| | data | data | (multiple pipe-delimited segments in one line)
_TABLE_SINGLELINE_RE = re.compile(r'\|[^\n]*\|\s*\|[^\n]*\|\s*(?:\|[^\n]*\|\s*)+')
# Default marker pattern stripped from TTS text (opening/closing tags + tool output).
# Overridable at runtime via POCKET_TTS_HERMES_MARKER_PATTERN — see _strip_hermes_marker_lines.
DEFAULT_HERMES_MARKER_PATTERN = r'/?\[[/\s]*(?:terminal|OUT-OF-BAND USER MESSAGE)[^\]]*\]'
_FILENAME_RE = re.compile(
    # Do not freeze bare decimals as filenames, including ones with trailing zeros.
    r'(?<!\.)\b(?!\d+\.\d+(?![\w-]|\.[\w-]))'
    r'[a-z0-9_-]+\.[a-z0-9_-]{2,}(?:\.[a-z0-9._-]+)*\b', re.IGNORECASE
)
# Conventional documentation filenames have predictable spoken forms. Match the
# complete name only; leave URLs, paths, and arbitrary filenames alone.
_DOC_FILENAME_RE = re.compile(
    r'(?<![-\w./+\\])(?:README|SPEC|DESIGN|AGENTS|SOUL)\.md(?![-\w/+\\]|\.\w)',
    re.IGNORECASE,
)
# Bare git-style short hashes (5-12 hex chars containing at least one digit AND one
# letter), e.g. "68187ab" or each half of a range like "52c36f7..68187ab". Git hashes are
# SHA-1/SHA-256, so they are always hex — restricting to [0-9a-f] keeps number+unit
# tokens ("2000ms", "24kHz") OUT of protection so the unit expander can read them (they
# used to be frozen here and reach the model unexpanded). Clients such as Open WebUI
# strip markdown before sending text to TTS, so backticked hashes arrive bare and the
# inline-code protection never fires — number expansion then mangles them ("sixty-eight
# thousand one hundred eighty-sevenab"), which makes the model skip or garble the
# surrounding words. Requiring both a digit and a letter (in either order) keeps normal
# words ("master", "remotes") and pure numbers ("12345" → "twelve thousand...")
# untouched, while catching hashes that start with a digit like "68187ab".
_BARE_HASH_RE = re.compile(r'\b(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{5,12}\b', re.IGNORECASE)
# Mixed alphanumeric tokens containing digits (usernames, repo names: "nemo404PDX").
# Without this protection the digit runs get expanded ("nemo four hundred four P D X"),
# which both garbles the reading and inflates token counts past pocket-tts's 50-token cap.
_MIXED_ALNUM_RE = re.compile(r'\b[A-Za-z]+\d[A-Za-z0-9]*\b')
_VERSION_RE = re.compile(r'\bv\d+\.\d+(?:[\w.]+)?\b', re.IGNORECASE)
_UNIX_PATH_RE = re.compile(r'(?<!\w)/(?:[a-z0-9._-]+/)*[a-z0-9._-]+', re.IGNORECASE)
# Bare URLs (https://example.com/path). Protected whole so the slash-connector pass never
# injects "slash" into them and number expansion can't touch their digits. Markdown link
# targets are already stripped by _strip_markdown_syntax; this catches bare URLs in prose.
# The backtick is excluded so a URL inside inline code stops at the closing backtick —
# otherwise the frozen token swallows it and a stray "`" leaks into the final text after
# restoration (the inline-code pass then can't match its span).
_URL_RE = re.compile(r'https?://[^\s<>"\')\]`]+', re.IGNORECASE)
_INLINE_WHITESPACE_RE = re.compile(r'[^\S\n]{2,}')
_NEWLINE_PADDING_RE = re.compile(r'[^\S\n]*\n[^\S\n]*')
_SENTENCE_RE = re.compile(r'[^.!?]+[.!?]+(?:["\')\]]+)?|[^.!?]+$')
_SOURCE_LINKS_TAIL_RE = re.compile(r'(?im)^\s*---\s*SOURCE LINKS\s*---\s*$[\s\S]*$')
_EMOJI_RE = re.compile(
    '['
    '\U0001F300-\U0001F5FF'
    '\U0001F600-\U0001F64F'
    '\U0001F680-\U0001F6FF'
    '\U0001F700-\U0001F77F'
    '\U0001F780-\U0001F7FF'
    '\U0001F800-\U0001F8FF'
    '\U0001F900-\U0001F9FF'
    '\U0001FA00-\U0001FA6F'
    '\U0001FA70-\U0001FAFF'
    '\u2600-\u26FF'
    '\u2700-\u27BF'
    ']+',
    re.UNICODE,
)

CONTRACTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bcan't\b", re.IGNORECASE), 'cannot'),
    (re.compile(r"\bwon't\b", re.IGNORECASE), 'will not'),
    (re.compile(r"\bdon't\b", re.IGNORECASE), 'do not'),
    (re.compile(r"\bdoesn't\b", re.IGNORECASE), 'does not'),
    (re.compile(r"\bdidn't\b", re.IGNORECASE), 'did not'),
    (re.compile(r"\bwouldn't\b", re.IGNORECASE), 'would not'),
    (re.compile(r"\bcouldn't\b", re.IGNORECASE), 'could not'),
    (re.compile(r"\bshouldn't\b", re.IGNORECASE), 'should not'),
    (re.compile(r"\bisn't\b", re.IGNORECASE), 'is not'),
    (re.compile(r"\baren't\b", re.IGNORECASE), 'are not'),
    (re.compile(r"\bwasn't\b", re.IGNORECASE), 'was not'),
    (re.compile(r"\bweren't\b", re.IGNORECASE), 'were not'),
    (re.compile(r"\bhaven't\b", re.IGNORECASE), 'have not'),
    (re.compile(r"\bhasn't\b", re.IGNORECASE), 'has not'),
    (re.compile(r"\bhadn't\b", re.IGNORECASE), 'had not'),
    (re.compile(r"\bmustn't\b", re.IGNORECASE), 'must not'),
    (re.compile(r"\bneedn't\b", re.IGNORECASE), 'need not'),
    (re.compile(r"\bi'm\b", re.IGNORECASE), 'I am'),
    (re.compile(r"\bi've\b", re.IGNORECASE), 'I have'),
    (re.compile(r"\bi'll\b", re.IGNORECASE), 'I will'),
    (re.compile(r"\bi'd\b", re.IGNORECASE), 'I would'),
    (re.compile(r"\byou're\b", re.IGNORECASE), 'you are'),
    (re.compile(r"\byou've\b", re.IGNORECASE), 'you have'),
    (re.compile(r"\byou'll\b", re.IGNORECASE), 'you will'),
    (re.compile(r"\byou'd\b", re.IGNORECASE), 'you would'),
    (re.compile(r"\bhe's\b", re.IGNORECASE), 'he is'),
    (re.compile(r"\bshe's\b", re.IGNORECASE), 'she is'),
    (re.compile(r"\bit's\b", re.IGNORECASE), 'it is'),
    (re.compile(r"\bit'll\b", re.IGNORECASE), 'it will'),
    (re.compile(r"\bwe're\b", re.IGNORECASE), 'we are'),
    (re.compile(r"\bwe've\b", re.IGNORECASE), 'we have'),
    (re.compile(r"\bwe'll\b", re.IGNORECASE), 'we will'),
    (re.compile(r"\bwe'd\b", re.IGNORECASE), 'we would'),
    (re.compile(r"\bthey're\b", re.IGNORECASE), 'they are'),
    (re.compile(r"\bthey've\b", re.IGNORECASE), 'they have'),
    (re.compile(r"\bthey'll\b", re.IGNORECASE), 'they will'),
    (re.compile(r"\bthey'd\b", re.IGNORECASE), 'they would'),
    (re.compile(r"\bhe'd\b", re.IGNORECASE), 'he would'),
    (re.compile(r"\bshe'd\b", re.IGNORECASE), 'she would'),
    (re.compile(r"\bhe'll\b", re.IGNORECASE), 'he will'),
    (re.compile(r"\bshe'll\b", re.IGNORECASE), 'she will'),
    (re.compile(r"\bthat's\b", re.IGNORECASE), 'that is'),
    (re.compile(r"\bthat'll\b", re.IGNORECASE), 'that will'),
    (re.compile(r"\bthere's\b", re.IGNORECASE), 'there is'),
    (re.compile(r"\bhere's\b", re.IGNORECASE), 'here is'),
    (re.compile(r"\bwhat's\b", re.IGNORECASE), 'what is'),
    (re.compile(r"\bwho's\b", re.IGNORECASE), 'who is'),
    (re.compile(r"\blet's\b", re.IGNORECASE), 'let us'),
)

ABBREVIATIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r'\be\.g\.,?', re.IGNORECASE), 'for example'),
    (re.compile(r'\bi\.e\.,?', re.IGNORECASE), 'that is'),
    (re.compile(r'\betc\.', re.IGNORECASE), 'et cetera'),
    (re.compile(r'\bvs\.', re.IGNORECASE), 'versus'),
    (re.compile(r'\bw/', re.IGNORECASE), 'with'),
    (re.compile(r'\bN/A\b', re.IGNORECASE), 'not applicable'),
    (re.compile(r'\bTL;DR\b', re.IGNORECASE), "too long, did not read"),
)

# Curated spoken forms for all-caps tokens that should NOT be read as spaced letters.
# Only entries whose spoken form differs from plain letter-spelling belong here — every
# other all-caps token is handled generically by _expand_all_caps_words: real English
# words (lowercased, e.g. "SLOW" -> "slow") and true acronyms (spelled out, e.g.
# "NASA" -> "N A S A"), decided via the pyspellchecker word-frequency dictionary.
ACRONYM_EXPANSIONS: dict[str, str] = {
    # Spoken as individual letters (spaced so the model reads each letter).
    'AI': 'A I', 'API': 'A P I', 'CPU': 'C P U', 'GPU': 'G P U', 'IP': 'I P',
    'URL': 'U R L', 'URI': 'U R I', 'UUID': 'U U I D', 'JSON': 'J S O N',
    'XML': 'X M L', 'HTML': 'H T M L', 'CSS': 'C S S', 'SQL': 'S Q L',
    'SSH': 'S S H', 'DNS': 'D N S', 'HTTP': 'H T T P', 'HTTPS': 'H T T P S',
    'TCP': 'T C P', 'UDP': 'U D P', 'LTE': 'L T E', 'WAN': 'W A N',
    'RAM': 'R A M', 'ROM': 'R O M', 'USB': 'U S B', 'HDD': 'H D D',
    'SSD': 'S S D', 'LED': 'L E D', 'LCD': 'L C D', 'TV': 'T V',
    'PC': 'P C', 'OS': 'O S', 'CLI': 'C L I', 'SDK': 'S D K',
    'IDE': 'I D E', 'CI': 'C I', 'CD': 'C D', 'CDN': 'C D N', 'OTA': 'O T A',
    'FAQ': 'F A Q', 'DIY': 'D I Y', 'FYI': 'F Y I', 'IMO': 'I M O',
    'ETA': 'E T A', 'CEO': 'C E O', 'CTO': 'C T O', 'COO': 'C O O',
    'KPI': 'K P I', 'ROI': 'R O I', 'SLA': 'S L A', 'SLO': 'S L O',
    'TTS': 'text to speech', 'STT': 'speech to text', 'LLM': 'large language model',
    'NLP': 'natural language processing', 'ML': 'machine learning',
    # Short all-caps acronyms that are NOT in the spellchecker/CMU dictionaries, so the
    # generic passes would read them as a word ("eos" -> whisper hears "iOS"/"Essex").
    # Spelled out letter by letter instead.
    'EOS': 'E O S', 'EOF': 'E O F', 'EOL': 'E O L',
    'AST': 'A S T',
    'README': 'read me',
    'LAN': 'lan',
    'SSN': 'S S N',
    # Context-dependent: real English words in the dictionary, but ALL-CAPS usage is a
    # time/era marker that must be spelled out ("nine AM" -> "nine A M", not "nine am").
    'AM': 'A M', 'PM': 'P M', 'AD': 'A D', 'BC': 'B C',
}

# Render standalone redaction labels as words, not literal bracketed identifiers.
_REDACTION_LABEL_RE = re.compile(
    r'\[(?P<identifier>ACCOUNT_?NUMBER|PRIVATE_?EMAIL|PRIVATE_?ADDRESS|PRIVATE_?PHONE)\]'
    r'(?![\[(])'
)
_REDACTION_SPEECH = {
    'ACCOUNTNUMBER': 'account number', 'PRIVATEEMAIL': 'private email',
    'PRIVATEADDRESS': 'private address', 'PRIVATEPHONE': 'private phone',
}
# Older Hermes Desktop builds strip identifier underscores before sending speech.
# Repair only known compact spellings; guessing word boundaries would mangle acronyms.
_COMPACT_IDENTIFIER_SPEECH = {
    'UPSTREAMAPIKEY': 'upstream A P I key', 'UPSTREAMBASEURL': 'upstream base U R L',
    'TRACERURL': 'tracer U R L', 'REFUSETHRESHOLD': 'refuse threshold',
    'AUDITPATH': 'audit path', 'MASKMODE': 'mask mode',
    'INVALIDFINALANSWER': 'invalid final answer',
    'DEFAULTCODEXBASEURL': 'default codex base U R L',
    # Seen spelled out letter by letter in real debug-proxy traffic (reports f4af2eee,
    # c9634d94): both parts are real words, so read them as words, not "U P S T ...".
    'UPSTREAMMODE': 'upstream mode', 'CODEXCLIENTID': 'codex client I D',
}
_COMPACT_IDENTIFIER_RE = re.compile(
    r'\b(?:' + '|'.join(_COMPACT_IDENTIFIER_SPEECH) + r')\b'
)
# Speak JSON argument assignment and the SSN key; leave the values and other keys alone.
_ARGS_OBJECT_RE = re.compile(r'\bargs\s*=\s*(?=\{\s*")')
_JSON_SSN_KEY_RE = re.compile(r'([,{]\s*)"ssn"(?=\s*:)')
_SPOKEN_VERSION_ROUTE_RE = re.compile(r'\bslash\s+v\s*(?=\d{1,3}\b)', re.IGNORECASE)
# Old speech clients can drop the filename and swallow a quoted URL's closing
# delimiters. Only remove the dangling assignment for a known URL constant.
_ORPHANED_URL_ASSIGNMENT_RE = re.compile(
    r'\(\s*:\d+\s+(DEFAULT_?CODEX_?BASE_?URL)\s*=\s*["\'](?=\s|$)'
)
_SOURCE_LINE_REF_RE = re.compile(
    r'(?<![\w./-])(?:[\w-]+/)*([\w-]+)\.(py|ts|tsx|js|jsx|rs|go|cs|java):'
    r'(\d+)(?:[-\u2013\u2014](\d+))?(?![\w/])'
)
_HTTP_API_ROUTE_RE = re.compile(r'(?<![\w:/.-])/v(\d+)((?:/[a-z][a-z0-9_-]*)+)(?![\w/-]|\.\w)', re.IGNORECASE)
_QUOTED_URL_ASSIGNMENT_RE = re.compile(
    r'(\b[A-Za-z][A-Za-z0-9_]*\s*)=\s*(["\'])https?://'
    r'([a-z0-9.-]+)(?::(\d{1,5}))?((?:/[a-z0-9_-]+)*)(?:[?#][^"\'\s]*)?\2', re.IGNORECASE
)
_SPOKEN_TECH_TERMS = {
    'e2e': 'end to end', 'grpc': 'G R P C',
    'ipv4': 'I P version four', 'ipv6': 'I P version six',
    'http/2': 'H T T P version two', 'http/3': 'H T T P version three',
    'usb-c': 'U S B C',
    # jsonl is said as a word ("jayson ell"), never the letter run "J S O N L"
    'jsonl': 'jayson ell',
}
_SPOKEN_TECH_RE = re.compile(
    r'(?<![\w/.-])(?:' + '|'.join(map(re.escape, _SPOKEN_TECH_TERMS)) + r')(?![\w/]|\.\w)',
    re.IGNORECASE,
)


def _speak_source_line(match: re.Match[str]) -> str:
    stem, extension, start, stop = match.groups()
    line = f'lines {start} to {stop}' if stop else f'line {start}'
    return f"{re.sub(r'[_-]+', ' ', stem).lower()} dot {' '.join(extension.upper())}, {line}"


# Extensions that are pronounced as words rather than letter by letter. "jsonl" is
# commonly said "jay-sawn ell"/"jayson ell", NOT the letter run "J S O N L" — the
# spelled form was heard as static in debug-proxy clips and rejected by ear.
_EXTENSION_SPEECH = {
    'jsonl': 'jayson ell',
}


def _speak_filename(match: re.Match[str]) -> str:
    # Spoken form of a bare filename: underscore/hyphen-separated stem words plus each
    # dotted extension part. Most extensions are spelled out letter by letter (following
    # the _speak_source_line convention, 'test_proxy.py' -> 'test proxy dot P Y'); a few
    # have a curated word pronunciation in _EXTENSION_SPEECH ('reports.jsonl' ->
    # 'reports dot jayson ell'). Freezing the raw token instead let sentencepiece shred
    # the '.' and the extension ("reports.jsonl" was heard as "Sun will part" /
    # "Jessilapart" — debug-proxy reports 885a566e, 0eaeb22b).
    parts = [p for p in match.group(0).split('.') if p]
    stem, *extensions = parts
    spoken = re.sub(r'[_-]+', ' ', stem).lower()
    for extension in extensions:
        pronounced = _EXTENSION_SPEECH.get(extension.lower())
        if pronounced is None:
            lower_ext = extension.lower()
            if len(lower_ext) <= 5:
                # Short parts are extension-like: spell them out letter by letter
                # ("run4.log" -> "L O G", "reports.json" -> "J S O N").
                pronounced = ' '.join(extension.upper())
            else:
                # Long dotted parts are code identifiers, not extensions: never recite the
                # alphabet for them. Split into dictionary words when possible ("engine dot
                # recovertasks" was heard letter by letter — report 200eb921), otherwise
                # read the word as-is (the model reads bare compounds like "schemaversion"
                # acceptably; letter runs were rejected by ear).
                pronounced = _split_compound_word(lower_ext) or lower_ext
        spoken += ' dot ' + pronounced
    return spoken


# IPv4 must resolve before the generic filename matcher claims it (its stem/extension
# classes happily match "192.168.1.5"). expand_ip_addresses reads each octet as digit
# words ("one nine two dot one six eight dot one dot five") — the conventional way to
# say an address, and the expander the number preprocessor already ships with but could
# never reach because filename protection froze bare IPs first.
_IPV4_RE = re.compile(r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b')


def _speak_quoted_url_assignment(match: re.Match[str]) -> str:
    key, _, host, port, path = match.groups()
    # Only read scheme-free host, port and path. Queries and fragments may contain secrets.
    host_words = host.lower().replace('.', ' dot ')
    path_words = path.lower().replace('/', ' slash ').replace('-', ' dash ').replace('_', ' underscore ')
    path_words = re.sub(r'\bapi\b', 'API', path_words)
    port_words = f' port {port}' if port else ''
    return f'{key.rstrip()} equals {host_words}{port_words}{path_words}'
# A lowercase status assignment is an HTTP initialism, not a word.
_HTTP_STATUS_RE = re.compile(r'\bhttp(?=\s*=\s*[1-5][0-9]{2}\b)', re.IGNORECASE)

# Upper- and lowercase snake_case identifiers, optionally wrapped in Markdown emphasis. The
# markdown underscore rules would strip the separators and fuse the parts into one all-caps
# blob that gets letter-spelled ("F A L L B A C K U N K N O W N ..."), which sounds like
# static; each underscore-separated part is resolved on its own instead.
_SNAKE_CASE_RE = re.compile(
    r'(?<!\w)(?P<wrap>_{0,3})'
    r'(?P<identifier>[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+|[a-z][a-z0-9]*(?:_[a-z0-9]+)+)'
    r'(?P=wrap)(?!\w)'
)

# Say the product name as "Pocket T T S" instead of "pocket text to speech".
# Literal URLs, Unix paths, and filenames have already been protected. The trailing
# lookahead rejects longer words or names, but allows a sentence-ending period.
_PRODUCT_NAME_RE = re.compile(
    r'(?<!\w)(?:docker[\s_-])?pocket[\s_-]?tts\b(?![\w.-]*\w)', re.IGNORECASE
)


def _product_name_replacement(match: re.Match[str]) -> str:
    # TTS is spelled out as letters — that's how the name is actually said.
    return 'Docker Pocket T T S' if match.group(0)[:6].lower() == 'docker' else 'Pocket T T S'


PUNCT_RULES: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r'\.{2,}'), '\x02EL\x03', ','),
    (re.compile(r'[—–]'), '\x02DA\x03', ','),
    (re.compile(r'[!?]{2,}'), '\x02MP\x03', '.'),
)

EMOJI_DESCRIPTIONS: dict[str, str] = {
    '😀': '<grin>',
    '😃': '<smile>',
    '😄': '<laugh>',
    '😁': '<grin>',
    '😆': '<laugh>',
    '😅': '<sweat laugh>',
    '😂': '<laugh>',
    '🤣': '<laugh>',
    '😊': '<smile>',
    '😇': '<smile>',
    '🙂': '<smile>',
    '😉': '<wink>',
    '😍': '<heart eyes>',
    '🥰': '<heart>',
    '😘': '<kiss>',
    '😜': '<tongue wink>',
    '😎': '<cool>',
    '😢': '<sad>',
    '😭': '<cry>',
    '😤': '<huff>',
    '😡': '<angry>',
    '🤔': '<thinking>',
    '🤷': '<shrug>',
    '👍': '<thumbs up>',
    '👎': '<thumbs down>',
    '👋': '<wave>',
    '🙏': '<please>',
    '💪': '<strong>',
    '🔥': '<fire>',
    '✅': '<check>',
    '❌': '<cross>',
    '⚠': '<warning>',
    '⚠️': '<warning>',
    '💡': '<idea>',
    '❤️': '<heart>',
    '💔': '<broken heart>',
    '⭐': '<star>',
    '🌟': '<star>',
    '🎉': '<celebrate>',
    '🎊': '<celebrate>',
    '🚀': '<rocket>',
    '💯': '<hundred>',
    '🤝': '<handshake>',
    '🫡': '<salute>',
}


@dataclass(slots=True)
class TtsPipelineConfig:
    normalize: bool = True
    skip_code_blocks: bool = True
    code_block_phrase: str = DEFAULT_CODE_BLOCK_PHRASE
    emoji_handling: EmojiHandling = 'strip'
    segmentation: SegmentationMode = 'sentence'
    max_segment_chars: int = MAX_SEGMENT_CHARS
    # Hard per-segment token cap (pocket-tts's 50-token chunk limit). None disables the
    # tokenizer-based pass and relies on max_segment_chars alone.
    max_segment_tokens: int | None = MAX_SEGMENT_TOKENS
    # Expand contractions ("isn't" -> "is not"). pocket-tts reads raw contractions fine —
    # the tokenizer keeps them as natural tokens (▁isn' t) — so expansion is purely a
    # stylistic choice that makes speech sound formal/robotic ("is not it"). Off by default
    # for natural, conversational delivery; enable to force full forms.
    expand_contractions: bool = False
    run_number_expansion: bool = True
    drop_source_links_section: bool = False
    # Regex of client markers to strip (whole line removed). None → default pattern.
    marker_pattern: str | None = None


@dataclass(slots=True)
class TtsNormDebugResult:
    original: str
    normalized: str
    segments: list[str]
    steps: list[tuple[StageName, str]] = field(default_factory=list)


# Only the number-expansion stages are enabled; everything else in this project's
# pipeline is handled by the other normalisation steps (see below). All of these
# are TextPreprocessor defaults — listed explicitly to document intent.
_NUMBER_PREPROCESSOR = TextPreprocessor(
    replace_numbers=True,
    replace_floats=True,
    expand_model_names=True,
    expand_ordinals=True,
    expand_percentages=True,
    expand_currency=True,
    expand_time=True,
    expand_ranges=True,
    expand_units=True,
    expand_scale_suffixes=True,
    expand_scientific_notation=True,
    expand_fractions=True,
    expand_decades=True,
    expand_phone_numbers=True,
    expand_ip_addresses=True,
    normalize_leading_decimals=True,
    remove_html=True,
    normalize_unicode=True,
)


def normalize_tts_text(text: str, config: TtsPipelineConfig | None = None) -> str:
    """Normalize text for TTS without segmenting it."""
    active_config = config or TtsPipelineConfig()
    normalized, _steps = _normalize_internal(text, active_config)
    return _restore_punctuation(normalized)


def segment_tts_text(text: str, config: TtsPipelineConfig | None = None) -> list[str]:
    """Normalize and segment text for TTS synthesis."""
    active_config = config or TtsPipelineConfig()
    normalized, _steps = _normalize_internal(text, active_config)
    return _segment_normalized_text(normalized, active_config)


def debug_normalize(text: str, config: TtsPipelineConfig | None = None) -> TtsNormDebugResult:
    """Return normalized text, final segments, and per-stage outputs."""
    active_config = config or TtsPipelineConfig()
    normalized, steps = _normalize_internal(text, active_config)
    return TtsNormDebugResult(
        original=text,
        normalized=_restore_punctuation(normalized),
        segments=_segment_normalized_text(normalized, active_config),
        steps=steps,
    )


def _normalize_internal(
    text: str, config: TtsPipelineConfig
) -> tuple[str, list[tuple[StageName, str]]]:
    steps: list[tuple[StageName, str]] = []

    result = _sanitize_text(text)
    if config.drop_source_links_section:
        result = strip_source_links_tail(result)
    # Strip tables early — before Hermes markers, since single-line tables may contain
    # marker text inside cells that would otherwise eat the entire line
    result = _strip_tables_for_tts(result)
    # Strip client marker lines after tables so [terminal] inside table cells is already gone
    result = _strip_hermes_marker_lines(result, config.marker_pattern)
    steps.append(('sanitize', result))

    if not config.normalize:
        result = _collapse_whitespace(result)
        steps.append(('emojiExpansion', result))
        steps.append(('markdownCleanup', result))
        steps.append(('numberNorm', result))
        steps.append(('whitespaceCleanup', result))
        return result, steps

    result = _apply_emoji_expansion(result, config.emoji_handling)
    steps.append(('emojiExpansion', result))

    result = _replace_structured_blocks_for_tts(result, config)
    protected_text, token_map = _protect_tokens(result)
    protected_text = _strip_markdown_syntax(protected_text)
    protected_text = _apply_emoji_strip(protected_text, config.emoji_handling)
    steps.append(('markdownCleanup', protected_text))

    protected_text = _normalize_apostrophes(protected_text)
    if config.expand_contractions:
        protected_text = _expand_contractions(protected_text)
    protected_text = _expand_abbreviations(protected_text)
    protected_text = _expand_acronyms(protected_text)
    protected_text = _normalize_dot_prefixed_tokens(protected_text)
    # Plus connectors ("token+download", "2 + 2") run on the PROTECTED text — before number
    # expansion, after every protection pass — so a "+" inside a frozen token (version, path,
    # filename) is never touched and digits adjacent to the connector still get expanded
    # ("2+2" -> "two plus two"). A raw "+" reaching sentencepiece becomes an unknown token
    # and the model emits noise around it, so read it as "plus". Markdown list bullets
    # ("+ item") were already stripped by _strip_markdown_syntax.
    protected_text = _expand_plus_connectors(protected_text)
    # Assignment/comparison equals ("FRAMES_AFTER_EOS=6", "a==b") — same rationale as plus:
    # a raw "=" is an unknown sentencepiece token and the model emits noise around it.
    protected_text = _expand_equals_signs(protected_text)
    # "a != b" reaches sentencepiece as the same unknown raw tokens (audit row
    # "schemaversion != one" passed through unexpanded); read the operator as words.
    protected_text = _expand_not_equals(protected_text)
    if config.run_number_expansion:
        # Bare number ranges with en/em dashes ("lines 258–290") read as "to", matching both
        # the ASCII-hyphen behavior of number expansion ("12-16" -> "twelve to sixteen") and
        # the _speak_source_line convention for file:line ranges. Report 21158ecb fed "lines
        # 258–290" to the dash->comma PUNCT_RULES restore and it came out "two hundred
        # fifty-eight,two hundred ninety" — comma collision, no pause word. Digits required on
        # both sides; runs before number expansion while the operands are still digits. ASCII
        # hyphens never match here (number expansion already speaks those as "to"), so
        # UUID-ish tokens and dates keep their existing handling.
        protected_text = re.sub(r'(?<=\d)[ \t]*[\u2013\u2014][ \t]*(?=\d)', ' to ', protected_text)
        # Any remaining prose dash (spaced or not) is a comma pause with canonical spacing:
        # the PUNCT_RULES dash restore left "subprocess , rerunning" with a space before the
        # comma and "dash,here" collisions (reports ae9d3b5e/62f5eb92/66324a77, 21158ecb).
        protected_text = re.sub(r'[ \t]*[\u2013\u2014][ \t]*', ', ', protected_text)
        protected_text = _NUMBER_PREPROCESSOR.process(protected_text)
    # Slashes between LETTERS (repo paths, "and/or") — a raw "/" reaches sentencepiece as
    # <0x2F> (unknown control token) and the model emits noise around it. Runs AFTER number
    # expansion so digit pairs ("1/2", dates) are already fractions; frozen tokens (unix
    # paths, URLs, filenames) keep their slashes because they were protected earlier.
    # Symbol placeholders run BEFORE slash expansion so "imports/{sid}" becomes
    # "imports/ sid" and the enumeration rule can comma-join it. Raw braces/arrows/empty
    # parens reaching sentencepiece are unknown tokens the model drops or garbles.
    protected_text = _speak_symbol_placeholders(protected_text)
    protected_text = _expand_slash_connectors(protected_text)
    protected_text = _protect_punctuation(protected_text)
    protected_text = _restore_tokens(protected_text, token_map)
    steps.append(('numberNorm', protected_text))

    protected_text = _collapse_whitespace(protected_text)
    steps.append(('whitespaceCleanup', protected_text))

    return protected_text, steps


def _sanitize_text(text: str) -> str:
    cleaned = text.replace('\r\n', '\n').replace('\r', '\n')
    return cleaned


def _strip_hermes_marker_lines(text: str, marker_pattern: str | None = None) -> str:
    """Remove entire lines that contain client markers like [terminal] or [OUT-OF-BAND].

    ``marker_pattern`` semantics:
      - ``None``            → use DEFAULT_HERMES_MARKER_PATTERN (the Hermes default).
      - explicitly empty '' → disable marker stripping entirely.
      - a valid regex       → used as-is (case-insensitive); the whole line is removed.
      - an invalid regex    → log a warning and leave the text unchanged.

    This keeps the server decoupled from any one client's output format — override via
    POCKET_TTS_HERMES_MARKER_PATTERN if you feed a different client's transcript.
    """
    if marker_pattern is None:
        pattern = DEFAULT_HERMES_MARKER_PATTERN
    else:
        pattern = marker_pattern.strip()
        if not pattern:  # explicitly empty → disabled
            return text

    try:
        re.compile(pattern, re.IGNORECASE)  # validate; the raw string is embedded below
    except re.error as exc:
        logger.warning('Invalid POCKET_TTS_HERMES_MARKER_PATTERN %r (%s); skipping marker stripping', pattern, exc)
        return text

    # Match a full line (start to newline) containing the marker. The trailing .* is greedy
    # so it captures everything after the marker on the same line. Embed the raw pattern —
    # interpolating a compiled object would stringify to "re.compile(...)", not the regex.
    return re.sub(rf'^.*?(?:{pattern}).*\n?', '', text, flags=re.MULTILINE | re.IGNORECASE)


def _strip_tables_for_tts(text: str) -> str:
    """Remove markdown tables — pipes and separators are unreadable aloud."""
    # Handle multiline tables (each row on its own line)
    text = _TABLE_MULTILINE_RE.sub('', text)
    # Handle single-line tables (all rows concatenated without newlines)
    text = _TABLE_SINGLELINE_RE.sub('', text)
    return text


def strip_source_links_tail(text: str) -> str:
    """Strip trailing source-link appendix blocks commonly found in briefings."""
    return _SOURCE_LINKS_TAIL_RE.sub('', text).rstrip()


def _replace_structured_blocks_for_tts(text: str, config: TtsPipelineConfig) -> str:
    if not config.skip_code_blocks:
        return text
    phrase = config.code_block_phrase.strip() or DEFAULT_CODE_BLOCK_PHRASE
    return _CODE_BLOCK_RE.sub(phrase, text)


def _strip_markdown_syntax(text: str) -> str:
    text = _IMAGE_RE.sub('', text)
    text = _LINK_RE.sub(r'\1', text)
    text = _HEADING_RE.sub('', text)
    text = _HR_RE.sub('', text)
    text = _BOLD_ITALIC_RE.sub(r'\1', text)
    text = _BOLD_RE.sub(r'\1', text)
    text = _ITALIC_STAR_RE.sub(r'\1', text)
    text = _BOLD_UNDERSCORE_RE.sub(r'\1', text)
    text = _ITALIC_UNDERSCORE_RE.sub(r'\1', text)
    text = _BLOCKQUOTE_RE.sub('', text)
    text = _UNORDERED_LIST_RE.sub('', text)
    text = _ORDERED_LIST_RE.sub('', text)
    # Tables are unreadable aloud — strip them entirely (pipes, separators, data rows)
    text = _strip_tables_for_tts(text)
    return text


def _apply_emoji_expansion(text: str, mode: EmojiHandling) -> str:
    if mode != 'describe':
        return text
    return _EMOJI_RE.sub(lambda m: EMOJI_DESCRIPTIONS.get(m.group(0), ''), text)


def _apply_emoji_strip(text: str, mode: EmojiHandling) -> str:
    if mode == 'keep':
        return text
    return _EMOJI_RE.sub('', text)


def _protect_tokens(text: str) -> tuple[str, dict[str, str]]:
    token_map: dict[str, str] = {}
    counter = 0

    def protect(pattern: re.Pattern[str], value_fn=None, skip_camel: bool = False) -> None:
        nonlocal text, counter

        def replace(match: re.Match[str]) -> str:
            nonlocal counter
            # Tokens with an embedded acronym (HTML5, WebUI2) are left unprotected so the
            # camel pass in _expand_acronyms can decompose them ("H T M L 5") instead of
            # freezing them whole — sentencepiece would shred a frozen one into letters.
            if skip_camel and _CAMEL_ACRONYM_RE.fullmatch(match.group(0)):
                return match.group(0)
            # No underscore in the token: _ITALIC_UNDERSCORE_RE / _BOLD_UNDERSCORE_RE match
            # on '_' pairs and would eat the separator of any two protected tokens in the
            # same text, making them unrecoverable (literal \x02PROT..\x03 garbage then
            # reaches the TTS model, which skips or garbles the surrounding words).
            token = f'\x02PROT{_alpha_token(counter)}\x03'
            counter += 1
            token_map[token] = value_fn(match) if value_fn else match.group(0)
            return token

        text = pattern.sub(replace, text)

    text = _ORPHANED_URL_ASSIGNMENT_RE.sub(r'\1,', text)
    text = _QUOTED_URL_ASSIGNMENT_RE.sub(_speak_quoted_url_assignment, text)
    protect(_SOURCE_LINE_REF_RE, lambda m: _NUMBER_PREPROCESSOR.process(_speak_source_line(m)))
    # Match API routes after URLs so no path inside a URL is picked up.
    protect(_VERSION_RE)
    # Protect literal URLs, paths and filenames before splitting their underscore parts.
    def _url_value(match: re.Match[str]) -> str:
        return match.group(0).rstrip('.,;:!?)')

    protect(_URL_RE, _url_value)
    protect(_HTTP_API_ROUTE_RE, lambda m: _NUMBER_PREPROCESSOR.process(
        f"slash vee {m[1]}{m[2].replace('/', ' slash ').replace('-', ' dash ').replace('_', ' underscore ')}"
    ))
    protect(_UNIX_PATH_RE)
    # Desktop may have converted the path’s delimiters into words already.
    text = _SPOKEN_VERSION_ROUTE_RE.sub('slash vee ', text)
    # Repair accidental joins at common prose sentence starts before the
    # filename matcher sees them. This does not touch inline code or URLs.
    text = ''.join(
        part if index % 2 else _JOINED_SENTENCE_RE.sub('. ', part)
        for index, part in enumerate(re.split(r'(`[^`]+`)', text))
    )
    protect(
        _DOC_FILENAME_RE,
        lambda m: ACRONYM_EXPANSIONS.get(m.group(0)[:-3].upper(), m.group(0)[:-3].lower())
        + ' dot M D',
    )
    protect(_IPV4_RE, lambda m: expand_ip_addresses(m.group(0)))
    protect(_FILENAME_RE, _speak_filename)
    protect(_SPOKEN_TECH_RE, lambda m: _SPOKEN_TECH_TERMS[m[0].lower()])
    # Resolve identifiers before Markdown can erase their underscores or inline code
    # can freeze the unpronounceable spelling. Consume paired emphasis underscores too.
    protect(_REDACTION_LABEL_RE, lambda m: _REDACTION_SPEECH[m['identifier'].replace('_', '')])
    protect(_COMPACT_IDENTIFIER_RE, lambda m: _COMPACT_IDENTIFIER_SPEECH[m[0]])
    protect(_HTTP_STATUS_RE, lambda _: 'H T T P')
    protect(_SNAKE_CASE_RE, _resolve_snake_case)
    protect(_PRODUCT_NAME_RE, _product_name_replacement)
    protect(_BARE_HASH_RE, skip_camel=True)
    # Mixed letters+digits (nemo404PDX, llama3): RESOLVE to a spoken form at protection
    # time instead of freezing the raw token — sentencepiece shreds a frozen one into
    # subword garbage ("NEMO 4DD"). Parts resolve like the camel pass; digits stay intact
    # for number expansion. Tokens with an embedded acronym (HTML5) are left unprotected
    # (skip_camel) so _expand_acronyms decomposes them instead.
    protect(_MIXED_ALNUM_RE, _resolve_mixed_alnum, skip_camel=True)
    # Inline code runs LAST: every other pattern has already resolved or frozen its tokens,
    # so the span freezes as one unit whose content is already in spoken form — identifiers
    # read naturally ("FRAMES_AFTER_EOS=6" -> "frames after E O S equals 6"), mixed-alnum
    # resolves instead of being shredded by sentencepiece ("nemo404PDX" -> "nemo four hundred
    # four P D X"), and URLs/paths stay intact. The span's value may contain inner protection
    # tokens; _restore_tokens unwraps them (outer-first, reverse insertion order).
    def _inline_code_value(match: re.Match[str]) -> str:
        # Bare all-caps words and initialisms inside backticks need the same
        # treatment as prose. Already-protected filenames and identifiers stay intact.
        content = _expand_acronyms(match.group(1))
        # Symbols inside a frozen span never see the main connector/number passes (which run
        # on protected text), so apply them here in pipeline order — plus, equals, number
        # expansion, slash. A raw "=", "+" or "/" reaching sentencepiece is an unknown token
        # and the model emits noise around it (whisper heard "Essex" for "="). Operands may be
        # protection-token boundaries; skip_filenames keeps a "+" inside an unprotectable
        # filename ("a+b.txt") raw.
        content = _expand_plus_connectors(content, skip_filenames=True)
        content = _expand_equals_signs(content)
        content = _NUMBER_PREPROCESSOR.process(content)
        return _expand_slash_connectors(content)

    # Hermes Desktop may have removed the backticks already.
    text = _ARGS_OBJECT_RE.sub('args equals ', text)
    text = _JSON_SSN_KEY_RE.sub(r'\1"social security number"', text)
    protect(_INLINE_CODE_RE, _inline_code_value)
    return text, token_map


def _alpha_token(counter: int) -> str:
    value = counter
    chars: list[str] = []
    while True:
        value, remainder = divmod(value, 26)
        chars.append(chr(ord('a') + remainder))
        if value == 0:
            break
        value -= 1
    return ''.join(reversed(chars))


def _restore_tokens(text: str, token_map: dict[str, str]) -> str:
    # Restore in REVERSE insertion order: a later (outer) pattern may have wrapped an
    # earlier (inner) protected span — e.g. `FALLBACK_UNKNOWN_VOICE` where the snake-case
    # pass resolved the identifier and the inline-code pass (which runs last) then froze the
    # whole span, embedding the inner token in its value. Restoring outer-first re-exposes
    # the inner one for its own replacement. (Flat, non-nested tokens restore identically
    # in either order.)
    for token, value in reversed(token_map.items()):
        text = text.replace(token, value)
    return text


def _normalize_apostrophes(text: str) -> str:
    return text.replace('\u2019', "'")


def _expand_contractions(text: str) -> str:
    for pattern, replacement in CONTRACTIONS:
        text = pattern.sub(lambda m, r=replacement: _match_case(m.group(0), r), text)
    return text


def _expand_abbreviations(text: str) -> str:
    for pattern, replacement in ABBREVIATIONS:
        text = pattern.sub(replacement, text)
    return text


def _expand_acronyms(text: str) -> str:
    """Normalize all-caps tokens so TTS reads them consistently.

    Case-sensitive on the all-caps token, so mixed-case words (ffmpeg, iPhone) are left
    alone. Resolution order per token:
      1. ACRONYM_EXPANSIONS — curated spoken forms ("TTS" -> "text to speech").
      2. Real English word (pyspellchecker dictionary) -> lowercased and read as a word
         ("SLOW" -> "slow", sentence-initial capital preserved). Without this, the
         sentencepiece tokenizer splits all-caps words into single letters and the model
         spells them out ("S L O W").
      3. Word-acronym (CMU Pronouncing Dictionary) -> lowercased and read as a word
         ("NASA" -> "nasa", not "N A S A"). An initialism's CMU entry is its letters
         spelled out (FBI -> /f b ay/); a word-acronym has a genuine pronunciation.
      4. Initialism / unknown token -> spelled out letter by letter ("FBI" -> "F B I").

    If the dictionaries are unavailable (pyspellchecker/pronouncing not installed),
    unknown tokens fall back to letter-spelling — the previous behavior for everything
    outside the curated list.

    A second, case-sensitive pass handles mixed-case tokens with an embedded acronym
    ("WebUI", "OpenAI"): they decompose at case boundaries and each part resolves with
    the same rules ("WebUI" -> "web U I"). Without this, sentencepiece shreds them into
    letters (▁We b U I) and the model spells out the tail. Single-uppercase words
    (iPhone, MacBook) tokenize cleanly and are left alone.
    """
    def replace(match: re.Match[str]) -> str:
        token = match.group(0)
        if len(token) < 2:
            return token
        spoken = ACRONYM_EXPANSIONS.get(token)
        if spoken:
            return spoken
        if _is_english_word(token):
            # ALL-CAPS on a real word is emphasis (or a proper noun) — either way it must be
            # read as a word, not spelled out letter by letter ("SLOW" -> "slow", not
            # "S L O W"). Capitalization carries no pronunciation information for the model,
            # so lowercase it fully.
            return token.lower()
        if _is_word_acronym(token):
            # Word-acronyms are pronounced as a single word even though they aren't in the
            # general dictionary ("NASA" -> "nasa", not "N A S A"). Decided via the CMU
            # Pronouncing Dictionary: an initialism's entry is its letters spelled out, a
            # word-acronym's is a real pronunciation.
            return token.lower()
        if len(token) >= 8:
            # Unknown compound of two real words ("INVALIDREFERENCE", "SOURCEMISSING"):
            # read the words instead of reciting the alphabet — debug-proxy reports
            # 200eb921 and 7c22e428 heard 12-16 letter runs for these constants.
            split = _split_compound_word(token)
            if split:
                return split
        return ' '.join(token)

    text = _ALL_CAPS_WORD_RE.sub(replace, text)
    # Mixed-case tokens with embedded acronyms ("WebUI", "OpenAI") are not caught by the
    # all-caps pass: sentencepiece shreds them into letters (▁We b U I) and the model spells
    # out the tail. Decompose at case boundaries and resolve each part with the same rules —
    # real words lowercase ("Web" -> "web"), acronyms keep their resolution ("UI" -> "U I").
    return _CAMEL_ACRONYM_RE.sub(_decompose_camel_acronym, text)


_ALL_CAPS_WORD_RE = re.compile(r'\b[A-Z]{2,}\b')
# Mixed-case tokens containing an embedded acronym: at least two consecutive uppercase
# letters somewhere after the first (WebUI, OpenAI). Single-uppercase words
# (iPhone, MacBook) tokenize cleanly and read fine as-is, so they are left alone.
# The (?<!\x02) lookbehind keeps this from matching INSIDE a protected token
# (\x02PROTa\x03 — "PROTa" looks like a camel token); without it the pass mangles every
# protected span in the text and _restore_tokens can no longer find them.
_CAMEL_ACRONYM_RE = re.compile(r'(?<!\x02)\b[A-Z][a-z0-9]*[A-Z]{2}[A-Za-z0-9]*\b')


def _decompose_camel_acronym(match: re.Match[str]) -> str:
    """Resolve a mixed-case token part by part (WebUI -> "web U I")."""
    token = match.group(0)
    inflected = re.fullmatch(r"([A-Z]{2,})(s|es|ed|ing|er|ers|est|ly|[a-z](?:ed|ing|er|ers|est))", token)
    if inflected:
        stem, suffix = inflected.groups()
        curated = ACRONYM_EXPANSIONS.get(stem)
        # Plural initialisms retain letter-by-letter pronunciation. Attach the
        # ending to the last letter so the model doesn't read "s" on its own.
        if suffix == 's' and curated:
            if re.fullmatch(r'[A-Z]( [A-Z])*', curated):
                return curated + "'s"
            return curated + 's'
        if not curated:
            if _is_english_word(token) and (_is_english_word(stem) or _is_word_acronym(stem)):
                return token.lower()
            if suffix == 's':
                word_acronym = _is_word_acronym(stem)
                if word_acronym:
                    return token.lower()
                if word_acronym is False:
                    return ' '.join(stem) + "'s"
    # Digits are kept as their own parts so nothing is dropped ("HTML5" -> "H T M L 5");
    # the number-expansion stage that runs later turns bare digits into words ("five").
    parts = re.findall(r'[A-Z]+(?![a-z])|[A-Z][a-z0-9]*|\d+', match.group(0))
    return ' '.join(_resolve_acronym_part(part) for part in parts)


def _resolve_mixed_alnum(match: re.Match[str]) -> str:
    """Spoken form of a mixed letters+digits token (nemo404PDX, llama3).

    Split at case/digit boundaries and resolve each part with the same rules as the
    camel pass — words lowercase ("llama"), acronyms spelled out ("PDX" -> "P D X"),
    digits expanded (the resolved value is frozen inside a protection token, so the
    number-expansion pass never sees it). Without this the token is frozen whole and
    sentencepiece shreds it into subword garbage (whisper heard "NEMO 4DD").
    """
    parts = re.findall(r'[A-Z]+(?![a-z])|[A-Za-z]+|\d+', match.group(0))
    resolved = []
    for part in parts:
        if part.isdigit():
            resolved.append(_NUMBER_PREPROCESSOR.process(part))
        else:
            resolved.append(_resolve_acronym_part(part))
    return ' '.join(resolved)


def _resolve_snake_case(match: re.Match[str]) -> str:
    """Speak an identifier without fusing words, spelling words, or dropping digits."""
    identifier = match.group('identifier')
    if identifier == 'pocket_tts':
        return 'Pocket T T S'
    if identifier == 'docker_pocket_tts':
        return 'Docker Pocket T T S'
    resolved: list[str] = []
    for component in identifier.split('_'):
        for part in re.findall(r'[A-Za-z]+|[0-9]+', component):
            if part.isdigit():
                # Restored after the main number pass, so resolve digits here.
                resolved.append(_NUMBER_PREPROCESSOR.process(part))
            elif part.islower():
                resolved.append(part)
            else:
                spoken = ACRONYM_EXPANSIONS.get(part)
                if spoken and re.fullmatch(r'[A-Z]( [A-Z])*', spoken):
                    resolved.append(spoken)
                elif spoken:
                    # Prose expansions are not appropriate inside identifiers.
                    resolved.append(' '.join(part))
                elif _is_english_word(part):
                    resolved.append(part.lower())
                else:
                    word_pronunciation = _is_word_acronym(part)
                    # Respect dictionary-confirmed initialisms. For unknown longer,
                    # vowel-bearing components, prefer the word/name reading.
                    if word_pronunciation or (
                        word_pronunciation is None and len(part) >= 5
                        and re.search(r'[AEIOUY]', part)
                    ):
                        resolved.append(part.lower())
                    else:
                        resolved.append(' '.join(part))
    return ' '.join(resolved)


def _resolve_acronym_part(part: str) -> str:
    """Spoken form of one case-boundary segment of a mixed-case token.

    Resolution mirrors the all-caps pass: curated spoken forms first, then real English
    words and word-acronyms lowercase ("Web" -> "web"), everything else spells out
    letter by letter ("UI" -> "U I").
    """
    spoken = ACRONYM_EXPANSIONS.get(part.upper())
    if spoken:
        return spoken
    if part.isupper():
        # All-caps segment: real words read as a word (rare), true acronyms spell out.
        if len(part) >= 2 and (_is_english_word(part) or _is_word_acronym(part)):
            return part.lower()
        return ' '.join(part)
    if _is_english_word(part) or _is_word_acronym(part):
        return part.lower()
    return part
_SPELL_CHECKER_CACHE: dict[str, object] = {}
_PRONOUNCING_CACHE: dict[str, object] = {}
# ARPAbet name for each letter — how a human spells it out ("FBI" -> /f b ay/). Used by
# _is_word_acronym to detect initialisms: if a token's CMU pronunciation equals its
# letters read one by one, it is spelled out rather than pronounced as a word.
_LETTER_PHONEMES = {
    'A': 'EY0', 'B': 'B IY1', 'C': 'S IY1', 'D': 'D IY1', 'E': 'IY1',
    'F': 'EH1 F', 'G': 'JH IY1', 'H': 'EY2 CH', 'I': 'AY1', 'J': 'JH EY1',
    'K': 'K EY1', 'L': 'EH1 L', 'M': 'EH1 M', 'N': 'EH1 N', 'O': 'OW1',
    'P': 'P IY1', 'Q': 'K Y UW1', 'R': 'AA1 R', 'S': 'EH1 S', 'T': 'T IY1',
    'U': 'Y UW1', 'V': 'V IY1', 'W': 'D AH1 B Y UW1', 'X': 'K S IH0',
    'Y': 'W AY1', 'Z': 'Z IY1',
}


def _load_spell_checker() -> object | None:
    """Load the pyspellchecker English word-frequency dictionary (cached).

    Returns None if pyspellchecker is not installed — callers then fall back to
    letter-spelling unknown all-caps tokens instead of lowercasing them.
    """
    if 'sc' in _SPELL_CHECKER_CACHE:
        return _SPELL_CHECKER_CACHE['sc']
    checker = None
    try:
        from spellchecker import SpellChecker

        checker = SpellChecker()
    except Exception as exc:  # pragma: no cover - depends on installed deps
        logger.warning('pyspellchecker unavailable (%s); all-caps words will be spelled out', exc)
    _SPELL_CHECKER_CACHE['sc'] = checker
    return checker


def _load_pronouncing() -> object | None:
    """Load the pronouncing (CMU Pronouncing Dictionary) module, cached.

    Returns None if not installed — callers then fall back to letter-spelling for
    unknown all-caps tokens instead of lowercasing word-acronyms like "NASA".
    """
    if 'pron' in _PRONOUNCING_CACHE:
        return _PRONOUNCING_CACHE['pron']
    module = None
    try:
        import pronouncing

        module = pronouncing
    except Exception as exc:  # pragma: no cover - depends on installed deps
        logger.warning('pronouncing unavailable (%s); word-acronyms will be spelled out', exc)
    _PRONOUNCING_CACHE['pron'] = module
    return module


def _phoneme_letters(phones: str) -> list[str]:
    """Reduce an ARPAbet string to its letters, ignoring stress digits and spacing."""
    return re.findall(r'[A-Z]+', re.sub(r'\d', '', phones.upper()))


def _is_word_acronym(token: str) -> bool | None:
    """True if an all-caps token is pronounced as a single word rather than spelled out.

    An initialism's CMU entry IS its letters read one by one (FBI -> /f b ay/), while a
    word-acronym has a genuine pronunciation (NASA -> /n ae s ah/). Tokens with no CMU
    entry are treated as initialisms (letter-spelling) — the safe default.
    """
    pron = _load_pronouncing()
    if pron is None:
        return None
    try:
        phones = pron.phones_for_word(token.lower())
    except Exception:  # pragma: no cover - defensive; a lookup error shouldn't kill TTS
        return None
    if not phones:
        return None
    actual = _phoneme_letters(phones[0])
    expected = _phoneme_letters(' '.join(_LETTER_PHONEMES.get(c, '') for c in token.upper()))
    # If the stored pronunciation is exactly the letters spelled out, it's an initialism.
    return bool(actual) and actual != expected


def _is_english_word(token: str) -> bool | None:
    """True/False if the dictionary decides, None if it is unavailable."""
    sc = _load_spell_checker()
    if sc is None:
        return None
    try:
        return token.lower() in sc
    except Exception:  # pragma: no cover - defensive; a lookup error shouldn't kill TTS
        return None


# Minimum length of each part when splitting an unknown compound into words.
# Two characters is safe because every part must still be a real dictionary word
# AND the split must cover the whole token: garbage like XPATHS stays uncovered
# and keeps its letter fallback, while 2-char tails such as "re" no longer force
# an alphabet recital ("SOURCELINEREFRE" was heard as S O U R C E ... — report
# 57be1f37; same for the RE-suffixed SSHASHLISTRE/SLASHLISTRE runs).
_COMPOUND_MIN_PART = 2
# Cap on parts: real code identifiers rarely exceed three words, and a tight cap
# keeps the word-break DP from inventing silly four-way splits of long garbage.
_COMPOUND_MAX_PARTS = 4


def _split_compound_word(word: str) -> str | None:
    """Split an unknown compound into dictionary words ("INVALIDREFERENCE" -> "invalid reference").

    Word-break dynamic programming over the same pyspellchecker dictionary as the all-caps
    resolution: every part must be a real word of at least _COMPOUND_MIN_PART characters,
    with at most _COMPOUND_MAX_PARTS parts; fewest parts wins. Returns None when the token
    is not a clean compound (or the dictionary is unavailable), so callers keep their
    existing fallbacks. Letter-spelling an 8+ character unknown was heard as an alphabet
    recital in debug-proxy reports (200eb921, 7c22e428) — and multi-word constants like
    COMPACTIDENTIFIERSPEECH (report e869827e: whisper heard a truncated "COMPACTIDENTIF")
    need three parts, so a two-way split is not enough.
    """
    sc = _load_spell_checker()
    if sc is None:
        return None
    w = word.lower()
    n = len(w)
    if n < 2 * _COMPOUND_MIN_PART or n > 64:
        return None
    try:
        # best[i] = fewest-part tuple covering w[:i]; None when unreachable.
        best: list[tuple[str, ...] | None] = [None] * (n + 1)
        best[0] = ()
        for end in range(1, n + 1):
            for start in range(max(0, end - 24), end - _COMPOUND_MIN_PART + 1):
                prev = best[start]
                if prev is None or len(prev) >= _COMPOUND_MAX_PARTS:
                    continue
                part = w[start:end]
                if part not in sc:
                    continue
                candidate = prev + (part,)
                current = best[end]
                if current is None or len(candidate) < len(current):
                    best[end] = candidate
        parts = best[n]
        if parts and len(parts) >= 2:
            return ' '.join(parts)
    except Exception:  # pragma: no cover - defensive; a lookup error shouldn't kill TTS
        return None
    return None


# Segments inside dot-prefixed tokens that are pure consonant clusters cannot be
# pronounced as words: the model fuses them with what follows ("dot stt venv" was
# heard as "Stanven"/"Stven" — debug-proxy reports 28a43267, dd984df9, 0eaeb22b).
# Spell such segments out letter by letter instead; keep segments containing a
# vowel (readable as words) plus the few consonant-only tokens that ARE spoken as
# words ("git").
_DOT_SEGMENT_WORD_EXCEPTIONS = frozenset({'git'})


def _speak_dot_segment(segment: str) -> str:
    # Curated word pronunciations win first: a bare ".jsonl" reached sentencepiece as
    # raw lowercase "jsonl" and the model could not pronounce it (whisper dropped the
    # token entirely — debug-proxy report 57be1f37), while the filename path already
    # says "jayson ell" for the same extension.
    spoken = _EXTENSION_SPEECH.get(segment.lower())
    if spoken is not None:
        return spoken
    if segment.lower() in _DOT_SEGMENT_WORD_EXCEPTIONS or re.search(r'[aeiouy]', segment):
        return segment
    return ' '.join(segment.upper())


def _normalize_dot_prefixed_tokens(text: str) -> str:
    def expand(match: re.Match[str]) -> str:
        prefix, body = match.group(1), match.group(2)
        segments = [s for s in re.split(r'[._-]+', body) if s]
        return prefix + 'dot ' + ' '.join(_speak_dot_segment(s) for s in segments)

    return re.sub(
        r'(^|[\s(/])\.([a-z0-9][a-z0-9._-]*)',
        expand,
        text,
        flags=re.IGNORECASE,
    )


# A plus sign used as a connector between two words ("token+download", "2 + 2"). Runs after
# token protection/restoration so URLs and filenames are already frozen — only standalone
# connectors remain (a "+" inside a protected filename like my+file.txt is never touched).
# Without this the raw "+" reaches sentencepiece, which shreds it into unknown tokens and
# the model emits noise around it. Operands must be word chars: allowing protection-token
# boundaries here would match "\x03+\w" INSIDE a frozen filename token ("my+file.txt").
_PLUS_CONNECTOR_RE = re.compile(r'(\w)\s*\+\s*(?=\w)')
# Same connector for inline-code content, where filenames are NOT yet protected (a "+" is
# not in _FILENAME_RE's char set, so "my+file.txt" stays raw). The (?!\.\w) lookahead skips
# a plus whose right operand continues into ".<word>" — that is part of a filename, not a
# connector. Operands may be protection-token boundaries ("\x02PROT..\x03+1").
_PLUS_CONNECTOR_CODE_RE = re.compile(r'([\w\x03])\s*\+\s*(?=[\w.\x02])(?!\.\w)')


def _expand_plus_connectors(text: str, skip_filenames: bool = False) -> str:
    pattern = _PLUS_CONNECTOR_CODE_RE if skip_filenames else _PLUS_CONNECTOR_RE
    return pattern.sub(lambda m: f"{m.group(1)} plus ", text)


# Assignment/comparison equals between operands ("FRAMES_AFTER_EOS=6", "a=b"). A raw "="
# reaching sentencepiece is an unknown token and the model emits noise around it (whisper
# heard "Essex"), so read it as "equals". Runs on PROTECTED text: a "=" inside a frozen
# token (inline code, path) is never touched. The left operand may be a protected-token
# terminator (\x03) because SCREAMING_SNAKE_CASE identifiers are already resolved by the
# time this runs ("FRAMES_AFTER_EOS=6" -> "\x02PROT..\x03=6"). Digits/words on the right
# still flow through number expansion afterwards.
_EQUALS_SIGN_RE = re.compile(r'([\w\x03])\s*={1,2}\s*(?=[\w\x02]|["\'][^\s"\']|[+-](?:\d|\.\d))')


def _expand_equals_signs(text: str) -> str:
    return _EQUALS_SIGN_RE.sub(lambda m: f"{m.group(1)} equals ", text)


# "a != b" — the "!" and "=" both reach sentencepiece as unknown raw tokens when left
# verbatim (audit row "schemaversion != one" passed through unexpanded). Same operand
# guards as _EQUALS_SIGN_RE; read the operator as words.
_NOT_EQUALS_RE = re.compile(r'([\w\x03])\s*!=\s*(?=[\w\x02])')


def _expand_not_equals(text: str) -> str:
    return _NOT_EQUALS_RE.sub(lambda m: f"{m.group(1)} is not equal ", text)


# A slash used as a separator between two words ("nemo404PDX/docker-pocket-tts" — repo
# paths, "and/or"). Runs on PROTECTED text so slashes inside frozen URLs/paths/filenames
# are never touched. Without this the raw "/" reaches sentencepiece as <0x2F> (an unknown
# control token) and the model emits noise around it (whisper heard "NEMO 400-4. P.D.").
# Operands may be protection-token boundaries (\x03/\x02) because both sides of a repo-path
# slash are usually frozen tokens ("...\x03/\x02..."). Digit-digit slashes in prose were
# already read as fractions by number expansion (which runs first); inside inline code the
# same number-expansion pass runs on the span's content before it is frozen, so "1/2" reads
# as a fraction there too — never a raw <0x2F> token.
_SLASH_CONNECTOR_RE = re.compile(r'([\w\x03])\s*/\s*(?=[\w\x02])')


_SLASH_LIST_RE = re.compile(r'(?<![\w\x02\x03.-])([A-Za-z][A-Za-z0-9_-]{1,14})\s*/\s*(?=[A-Za-z])')


def _expand_slash_connectors(text: str) -> str:
    # A slash between two bare short words is an enumeration ("seq/id/key/links/objects"),
    # not a path: reading every separator as "slash" was reported as awkward for lists of
    # field names (debug-proxy report 4e5e6029). Comma pauses read naturally. Only fires
    # when both sides are plain word tokens; anything touching a frozen token (repo paths,
    # URLs), a dot or digits keeps the "slash" rule below.
    text = _SLASH_LIST_RE.sub(lambda m: f"{m.group(1)}, ", text)
    return _SLASH_CONNECTOR_RE.sub(lambda m: f"{m.group(1)} slash ", text)


# Braced placeholders ("sessions/{sid}"), unicode arrows and empty call parens. sentencepiece
# shreds these raw symbols and the model drops or garbles them (reports 200eb921/7c22e428:
# "sessions/{sid}" was not heard at all, "Storage.recover()→lines()" came out as noise).
_BRACE_PLACEHOLDER_RE = re.compile(r'\{([A-Za-z_][A-Za-z0-9_]*)\}')


def _speak_symbol_placeholders(text: str) -> str:
    """Read placeholder contents; arrows become 'to'; empty call parens are dropped."""
    text = _BRACE_PLACEHOLDER_RE.sub(r' \1 ', text)
    text = text.replace('\u2192', ' to ')
    return re.sub(r'\(\)', ' ', text)


def _protect_punctuation(text: str) -> str:
    for pattern, token, _restore in PUNCT_RULES:
        text = pattern.sub(token, text)
    return text


def _restore_punctuation(text: str) -> str:
    for _pattern, token, restore in PUNCT_RULES:
        text = text.replace(token, restore)
    return text


def _collapse_whitespace(text: str) -> str:
    text = _NEWLINE_PADDING_RE.sub('\n', text)
    text = _INLINE_WHITESPACE_RE.sub(' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def _segment_normalized_text(text: str, config: TtsPipelineConfig) -> list[str]:
    trimmed = text.strip()
    if not trimmed:
        return []

    if config.segmentation == 'none':
        return [_restore_punctuation(trimmed)]

    if config.segmentation == 'paragraph':
        raw_segments = re.split(r'\n\s*\n+', trimmed)
        return _normalize_segments(raw_segments, config.max_segment_chars, config.max_segment_tokens)

    path_protected = _protect_path_dots_for_segmentation(trimmed)
    sentence_matches = _SENTENCE_RE.findall(path_protected)
    if not sentence_matches:
        return [_restore_punctuation(trimmed)]
    restored = [_restore_path_dots_after_segmentation(segment) for segment in sentence_matches]
    return _normalize_segments(restored, config.max_segment_chars, config.max_segment_tokens)


def _normalize_segments(segments: list[str], max_chars: int, max_tokens: int | None = None) -> list[str]:
    normalized: list[str] = []
    for segment in segments:
        cleaned = segment.strip()
        if not cleaned:
            continue
        for part in _split_long_segment(cleaned, max_chars):
            restored = _restore_punctuation(part.strip())
            if not restored:
                continue
            # Character caps are only a proxy for token counts — hash-dense or
            # acronym-heavy text can exceed pocket-tts's 50-token chunk cap well under
            # the character limit. Enforce the real cap with the model's own tokenizer.
            if max_tokens:
                normalized.extend(_split_segment_by_tokens(restored, max_tokens))
            else:
                normalized.append(restored)
    return normalized


_TOKENIZER_CACHE: dict[str, object] = {}


def _load_tokenizer() -> object | None:
    """Load pocket-tts's sentencepiece tokenizer (cached). Returns None if unavailable.

    Searches the configured model cache dir first, then the repo-local data dir and the
    HuggingFace cache — wherever `hf download kyutai/pocket-tts` may have landed it.
    """
    if 'sp' in _TOKENIZER_CACHE:
        return _TOKENIZER_CACHE['sp']

    candidates = [Path(p) for p in (os.environ.get('POCKET_TTS_MODEL_CACHE_DIR'), './data/models/pocket-tts') if p]
    candidates.append(Path.home() / '.cache' / 'huggingface')
    model_path: Path | None = None
    for root in candidates:
        try:
            matches = sorted(root.rglob('tokenizer.model'))
        except OSError:
            continue
        if matches:
            model_path = matches[0]
            break

    tokenizer = None
    if model_path is not None:
        try:
            from sentencepiece import SentencePieceProcessor

            sp = SentencePieceProcessor()
            sp.load(str(model_path))
            tokenizer = sp
        except Exception as exc:  # pragma: no cover - depends on installed deps
            logger.warning('Could not load sentencepiece tokenizer %s (%s); token cap disabled', model_path, exc)

    _TOKENIZER_CACHE['sp'] = tokenizer
    return tokenizer


def _count_tokens(text: str) -> int | None:
    """Token count under pocket-tts's own tokenizer, or None if unavailable."""
    sp = _load_tokenizer()
    if sp is None or not text.strip():
        return None
    try:
        return len(sp.encode(text))
    except Exception:  # pragma: no cover - defensive; tokenizer errors shouldn't kill TTS
        return None


def _split_segment_by_tokens(segment: str, max_tokens: int) -> list[str]:
    """Split a segment so every part is at most ``max_tokens`` tokens.

    Greedy word packing: keep appending words while the running total stays under the cap.
    A single unbreakable token longer than the cap is returned as-is (nothing to do).
    """
    if _count_tokens(segment) in (None, 0):
        return [segment] if segment.strip() else []

    parts: list[str] = []
    current: list[str] = []
    for word in segment.split():
        trial_count = _count_tokens(' '.join(current + [word]))
        if current and trial_count is not None and trial_count > max_tokens:
            parts.append(' '.join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        parts.append(' '.join(current))
    return parts


def _split_long_segment(text: str, max_chars: int) -> list[str]:
    parts: list[str] = []
    remaining = text.strip()
    while len(remaining) > max_chars:
        split_at = _find_split_point(remaining, max_chars)
        parts.append(remaining[:split_at].strip())
        remaining = remaining[split_at:].strip()
    if remaining:
        parts.append(remaining)
    return parts


def _find_split_point(text: str, max_chars: int) -> int:
    """Pick where to cut a segment that exceeds ``max_chars``.

    Preference order (all within the first ``max_chars`` characters):
      1. Just after weak punctuation (`,;:`) — natural pause points, mirroring
         pocket-tts's own fallback split set in text_chunking.split_into_best_sentences.
         Only considered in the latter half of the window so we don't produce tiny
         fragments that would make the audio choppy.
      2. The last space before ``max_chars`` (word boundary).
      3. A hard cut at ``max_chars`` (e.g., one unbroken token longer than the cap).

    Ending a segment on weak punctuation is safe downstream: pocket-tts's
    _ensure_terminal_punctuation replaces a trailing comma/colon with a period, so
    each chunk still gets clean sentence-final intonation.
    """
    min_split = max(1, max_chars // 2)
    for idx in range(max_chars - 1, min_split - 1, -1):
        if text[idx] in _WEAK_PUNCT:
            return idx + 1
    split_at = text.rfind(' ', 0, max_chars)
    if split_at <= 0:
        split_at = max_chars
    return split_at


def _protect_path_dots_for_segmentation(text: str) -> str:
    text = re.sub(
        r'(^|[\s(/])(\.[a-z0-9][a-z0-9._-]*)',
        lambda m: f"{m.group(1)}{m.group(2).replace('.', PATH_DOT_TOKEN)}",
        text,
        flags=re.IGNORECASE,
    )

    def replace_filename(match: re.Match[str]) -> str:
        token = match.group(0)
        if re.fullmatch(r'\d+\.\d+', token):
            return token
        return token.replace('.', PATH_DOT_TOKEN)

    text = _FILENAME_RE.sub(replace_filename, text)
    return re.sub(r'(?<=\d)\.(?=\d)', PATH_DOT_TOKEN, text)


def _restore_path_dots_after_segmentation(text: str) -> str:
    return text.replace(PATH_DOT_TOKEN, '.')


def _match_case(original: str, replacement: str) -> str:
    if original.isupper():
        return replacement.upper()
    if original[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement
