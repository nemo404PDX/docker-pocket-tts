from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.normalize import (
    TtsPipelineConfig,
    debug_normalize,
    normalize_tts_text,
    segment_tts_text,
)


def test_keeps_contractions_by_default():
    # pocket-tts reads raw contractions natively (the tokenizer keeps them as clean tokens),
    # so expansion is off by default for natural, conversational delivery.
    assert normalize_tts_text("don't stop") == "don't stop"


def test_expands_contractions_when_enabled():
    config = TtsPipelineConfig(expand_contractions=True)
    assert normalize_tts_text("don't stop", config) == 'do not stop'
    assert normalize_tts_text("isn't it", config) == 'is not it'


def test_normalizes_curly_apostrophes():
    # Curly apostrophes are normalized to straight ones regardless of expansion.
    assert normalize_tts_text("It's fine") == "It's fine"


def test_strips_basic_markdown():
    assert normalize_tts_text('Use **bold** and _italic_') == 'Use bold and italic'


def test_strips_html_tags():
    assert normalize_tts_text('Use <b>bold</b> and <em>italics</em>') == 'Use bold and italics'


def test_replaces_code_blocks_with_phrase():
    assert (
        normalize_tts_text('''```\ncode here\n```''')
        == ', see the code in the conversation history,'
    )


def test_expands_safe_abbreviations():
    assert normalize_tts_text('See e.g., the docs') == 'See for example the docs'


def test_leaves_bare_bc_unchanged():
    assert normalize_tts_text('bc it works') == 'bc it works'


def test_bare_filenames_are_spoken_not_frozen():
    # Debug-proxy reports 885a566e/0eaeb22b: a frozen raw filename reached sentencepiece
    # and was shredded ("reports.jsonl" -> "Sun will part"/"Jessilapart"). The stem now
    # reads as words and each extension part is spelled out; underscores still never
    # reach the model (the protection these tests originally guarded).
    assert normalize_tts_text('because.exe failed') == 'because dot E X E failed'
    assert normalize_tts_text('tool_result_failed.json') == 'tool result failed dot J S O N'


@pytest.mark.parametrize('name', ['README', '`README`', '**README**', '_README_'])
def test_readme_is_two_words_in_prose_and_markdown(name):
    assert normalize_tts_text(f'Open {name}.') == 'Open read me.'


def test_common_docs_names_are_spoken_but_paths_and_urls_stay_intact():
    text = 'Open `README.md` and `SPEC.md`. See /docs/README.md or https://example.com/README.md'
    assert normalize_tts_text(text) == (
        'Open read me dot M D and spec dot M D. '
        'See /docs/README.md or https://example.com/README.md'
    )


@pytest.mark.parametrize('source, spoken', [
    ('SKIPs', 'skips'),
    ('**SKIPs**', 'skips'),
    ('SKIPped', 'skipped'),
    ('FAILed', 'failed'),
    ('APIs', "A P I's"),
    ('GPUs', "G P U's"),
    ('URLs', "U R L's"),
    ('WebUI', 'web U I'),
])
def test_mixed_case_inflections_do_not_split_the_stem(source, spoken):
    assert normalize_tts_text(source) == spoken
    if not source.startswith('**'):
        assert normalize_tts_text(chr(96) + source + chr(96)) == spoken


@pytest.mark.parametrize('value, spoken', [
    ('0.8', 'zero point eight'),
    ('0.80', 'zero point eight zero'),
    ('10.25', 'ten point two five'),
    ('-0.8', 'negative zero point eight'),
])
def test_threshold_assignments_speak_decimals_intact(value, spoken):
    assignment = f'REFUSE_THRESHOLD={value}'
    expected = f'refuse threshold equals {spoken}'
    assert segment_tts_text(assignment) == [expected]
    assert segment_tts_text(chr(96) + assignment + chr(96)) == [expected]


def test_decimal_remains_one_segment_when_normalization_is_off():
    cfg = TtsPipelineConfig(normalize=False, segmentation='sentence')
    assert segment_tts_text('Set threshold to 0.80. Continue.', cfg) == [
        'Set threshold to 0.80.', 'Continue.',
    ]


def test_inline_code_uses_prose_pronunciation_without_changing_python_names():
    # json.loads now reads as "json dot L O A D S": filename protection runs before the
    # inline-code freeze, and a frozen raw dotted name reached sentencepiece intact only
    # by luck (see reports 885a566e/0eaeb22b for what that luck produced).
    text = 'The `SPEC` uses `AST` with `JSON`, `json.loads` and `INVALID_FINAL_ANSWER`.'
    assert normalize_tts_text(text) == (
        'The spec uses A S T with J S O N, json dot L O A D S and invalid final answer.'
    )


def test_normalizes_dot_prefixed_tokens():
    assert normalize_tts_text('load .env.local') == 'load dot env local'


def test_preserves_version_tokens():
    assert normalize_tts_text('v2.0.1 released') == 'v2.0.1 released'


def test_strips_emoji_and_collapses_whitespace_by_default():
    assert normalize_tts_text('text 😀 more') == 'text more'


def test_keeps_emoji_when_requested():
    config = TtsPipelineConfig(emoji_handling='keep')
    assert normalize_tts_text('text 😀 more', config) == 'text 😀 more'


def test_segments_none_mode():
    config = TtsPipelineConfig(segmentation='none')
    assert segment_tts_text('Hello world.', config) == ['Hello world.']


def test_segments_paragraph_mode():
    config = TtsPipelineConfig(segmentation='paragraph')
    assert segment_tts_text('Para one.\n\nPara two.', config) == ['Para one.', 'Para two.']


def test_segments_paragraph_mode_without_normalization():
    config = TtsPipelineConfig(normalize=False, segmentation='paragraph')
    assert segment_tts_text('Para one.\n\nPara two.', config) == ['Para one.', 'Para two.']


def test_segments_sentence_mode():
    config = TtsPipelineConfig(segmentation='sentence')
    assert segment_tts_text('First sentence. Second sentence.', config) == [
        'First sentence.',
        'Second sentence.',
    ]


def test_segments_sentence_mode_without_normalization():
    config = TtsPipelineConfig(normalize=False, segmentation='sentence')
    assert segment_tts_text('First sentence. Second sentence.', config) == [
        'First sentence.',
        'Second sentence.',
    ]


def test_sentence_mode_without_normalization_does_not_split_filenames():
    config = TtsPipelineConfig(normalize=False, segmentation='sentence')
    assert segment_tts_text('Load README.md now.', config) == ['Load README.md now.']


def test_sentence_mode_does_not_split_filenames():
    config = TtsPipelineConfig(segmentation='sentence')
    assert segment_tts_text('Load README.md now.', config) == ['Load read me dot M D now.']


def test_sentence_mode_handles_dot_tokens_without_false_split():
    config = TtsPipelineConfig(segmentation='sentence')
    assert segment_tts_text('Load .env.local here.', config) == ['Load dot env local here.']


def test_short_sentences_are_preserved():
    config = TtsPipelineConfig(segmentation='sentence')
    # "OK" is a real English word, so it's read as a word (lowercased), not spelled out.
    assert segment_tts_text('OK. No.', config) == ['ok.', 'No.']


def test_long_segment_splits_at_word_boundary():
    config = TtsPipelineConfig(segmentation='sentence', max_segment_chars=40)
    text = (
        'This is a deliberately long sentence that should split at a word boundary '
        'without losing any text or punctuation.'
    )
    segments = segment_tts_text(text, config)
    assert len(segments) > 1
    assert all(len(segment) <= 40 for segment in segments[:-1])
    assert ' '.join(segments).replace('  ', ' ') == text


def test_long_segment_prefers_comma_break():
    # A comma inside the window is a natural pause point — split there instead of
    # mid-clause, mirroring pocket-tts's own fallback split set (`,;:`).
    config = TtsPipelineConfig(segmentation='sentence', normalize=False, max_segment_chars=40)
    text = 'Alpha beta gamma delta epsilon zeta, eta theta iota kappa lambda mu nu xi omicron tail end.'
    segments = segment_tts_text(text, config)
    assert segments[0] == 'Alpha beta gamma delta epsilon zeta,'
    assert all(len(segment) <= 40 for segment in segments[:-1])
    # No text is lost across the split.
    assert ' '.join(segments).replace('  ', ' ') == text


def test_long_segment_falls_back_to_word_boundary_without_comma():
    # No weak punctuation in the window → fall back to the last word boundary
    # before max_chars (previous behavior).
    config = TtsPipelineConfig(segmentation='sentence', normalize=False, max_segment_chars=40)
    text = 'One two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen tail end.'
    segments = segment_tts_text(text, config)
    assert all(len(segment) <= 40 for segment in segments[:-1])
    assert ' '.join(segments).replace('  ', ' ') == text


def test_default_cap_keeps_segments_token_safe():
    # pocket-tts caps each generation chunk at 50 tokens; prose runs ~2.8-3.2
    # chars/token, so the default cap must keep comma-free sentences well under it.
    config = TtsPipelineConfig(segmentation='sentence', normalize=False)
    words = (
        'the quick brown fox jumps over the lazy dog and keeps running through the '
        'dark forest until it finally reaches the river bank at dawn'
    ).split()
    text = (' '.join(words * 3)).capitalize() + '.'
    segments = segment_tts_text(text, config)
    assert len(segments) > 1
    assert all(len(segment) <= 130 for segment in segments)
    assert ' '.join(segments).replace('  ', ' ') == text


def test_debug_output_contains_stage_trace():
    # Contraction expansion is off by default, so "don't" survives intact.
    result = debug_normalize("Use **bold** and don't panic.")
    stages = [stage for stage, _output in result.steps]
    assert stages == [
        'sanitize',
        'emojiExpansion',
        'markdownCleanup',
        'numberNorm',
        'whitespaceCleanup',
    ]
    assert result.normalized == "Use bold and don't panic."


def test_debug_output_expands_contractions_when_enabled():
    config = TtsPipelineConfig(expand_contractions=True)
    result = debug_normalize("Use **bold** and don't panic.", config)
    assert result.normalized == 'Use bold and do not panic.'


def test_source_links_tail_is_removed_when_enabled():
    config = TtsPipelineConfig(drop_source_links_section=True)
    text = 'Story content.\n\n--- SOURCE LINKS ---\n- https://example.com'
    assert normalize_tts_text(text, config) == 'Story content.'


def test_source_links_tail_kept_when_disabled():
    config = TtsPipelineConfig(drop_source_links_section=False)
    text = 'Story content.\n\n--- SOURCE LINKS ---\n- https://example.com'
    normalized = normalize_tts_text(text, config)
    # The section is kept (only its all-caps words are lowercased for consistent reading).
    assert 'source links' in normalized


# ─────────────────────────────────────────────
# Client-marker stripping (configurable pattern)
# ─────────────────────────────────────────────
def test_default_pattern_strips_hermes_markers():
    text = 'Before.\n[terminal] some tool output\nAfter.'
    # The marker line is removed; the surrounding single newline is preserved.
    assert normalize_tts_text(text, TtsPipelineConfig(normalize=False)) == 'Before.\nAfter.'


def test_custom_marker_pattern_is_used():
    # A different client's marker token — the whole line containing it is removed.
    config = TtsPipelineConfig(normalize=False, marker_pattern=r'\[TOOL\]')
    text = 'Keep this.\n[TOOL] output here\nKeep that too.'
    assert normalize_tts_text(text, config) == 'Keep this.\nKeep that too.'


def test_custom_marker_pattern_with_bracket_terminator():
    # Bracket-terminated markers (like the Hermes default) stop at the closing bracket.
    config = TtsPipelineConfig(normalize=False, marker_pattern=r'\[OUT\][^\]]*\]')
    text = 'One.\n[OUT] payload [nested] tail\nTwo.'
    assert normalize_tts_text(text, config) == 'One.\nTwo.'


def test_empty_marker_pattern_disables_stripping():
    # Explicit empty string disables marker stripping (default pattern would remove the line).
    config = TtsPipelineConfig(normalize=False, marker_pattern='')
    text = 'Before.\n[terminal] tool output\nAfter.'
    assert '[terminal]' in normalize_tts_text(text, config)


def test_invalid_marker_pattern_is_ignored():
    # Invalid regex → warning + no stripping (must not raise).
    config = TtsPipelineConfig(normalize=False, marker_pattern='(unclosed')
    text = 'Before.\n[terminal] tool output\nAfter.'
    assert '[terminal]' in normalize_tts_text(text, config)


def test_none_marker_pattern_uses_default():
    # None (unset) behaves exactly like the default pattern.
    text = 'Before.\n[OUT-OF-BAND USER MESSAGE] x\nAfter.'
    assert normalize_tts_text(text, TtsPipelineConfig(normalize=False)) == 'Before.\nAfter.'


# ─────────────────────────────────────────────
# Acronym / tech-term expansion (consistent pronunciation)
# ─────────────────────────────────────────────
def test_expands_all_caps_acronyms_to_letters():
    assert normalize_tts_text('The IP and CPU are busy.') == 'The I P and C P U are busy.'


def test_reads_lan_as_a_word_but_spells_lte():
    assert normalize_tts_text('Use LAN or LTE.') == 'Use lan or L T E.'
    assert normalize_tts_text('Use `LAN` or `LTE`.') == 'Use lan or L T E.'


@pytest.mark.parametrize('code', [False, True])
def test_redaction_labels_and_http_status_are_spoken_naturally(code):
    tags = ['[ACCOUNT_NUMBER]', '[PRIVATE_EMAIL]', '[PRIVATE_ADDRESS]', '[PRIVATE_PHONE]']
    status = 'http=200'
    if code:
        tags = [f'`{tag}`' for tag in tags]
        status = f'`{status}`'
    text = f'Replaced: {", ".join(tags)}. Zero raw PII, {status} masked-forward.'
    assert normalize_tts_text(text) == (
        'Replaced: account number, private email, private address, private phone. '
        'Zero raw P I I, H T T P equals two hundred masked-forward.'
    )


@pytest.mark.parametrize(('keys', 'label', 'code'), [
    ('UPSTREAM_API_KEY and MASK_MODE', 'ACCOUNT_NUMBER', True),
    ('UPSTREAMAPIKEY and MASKMODE', 'ACCOUNTNUMBER', False),
])
def test_reads_hermes_config_keys_and_argument_redactions(keys, label, code):
    assert normalize_tts_text(keys) == 'upstream A P I key and mask mode'
    args = 'args={"ssn":"[' + label + ']","note":"keep secret"}'
    if code:
        args = f'`{args}`'
    assert normalize_tts_text(args) == 'args equals {"social security number":"account number","note":"keep secret"}'


def test_compact_identifiers_from_real_traffic_are_read_as_words():
    # Debug-proxy reports f4af2eee/c9634d94: these arrived underscore-stripped from
    # Hermes Desktop and were spelled out letter by letter ("U P S T R E A M M O D E").
    assert normalize_tts_text('UPSTREAMMODE=codex') == 'upstream mode equals codex'
    assert normalize_tts_text('the CODEXCLIENTID') == 'the codex client I D'


@pytest.mark.parametrize('tick', ['', '`'])
def test_speaks_inline_source_references_endpoint_assignment_and_route(tick):
    text = (
        f'Endpoint ({tick}auth_constants.py:74 DEFAULT_CODEX_BASE_URL = "https://example.com/backend-api/codex"{tick}), '
        f'{tick}transport.py:39–43{tick} calls {tick}/v1/models{tick}.'
    )
    assert normalize_tts_text(text) == (
        'Endpoint (auth constants dot P Y, line seventy-four default codex base U R L equals '
        'example dot com slash backend dash A P I slash codex), transport dot P Y, lines '
        'thirty-nine to forty-three calls slash vee one slash models.'
    )


def test_cleans_known_url_assignment_that_older_hermes_truncated():
    assert normalize_tts_text('Endpoint ( :74 DEFAULTCODEXBASEURL = " then continue.') == (
        'Endpoint default codex base U R L, then continue.'
    )


def test_technical_pronunciations_and_missing_sentence_space():
    assert normalize_tts_text('E2E uses CI/CD, IPv6, HTTP/2 and gRPC.Okay, check USB-C.') == (
        'end to end uses C I slash C D, I P version six, H T T P version two and G R P C. Okay, check U S B C.'
    )


def test_reads_endpoint_with_port_but_never_its_query_or_fragment():
    out = normalize_tts_text('`ENDPOINT="https://example.org:8080/v1/models?key=not-for-speech#also-not"`')
    assert out.startswith('endpoint equals example dot org port ')
    assert out.endswith('slash vee one slash models')
    assert 'not-for-speech' not in out and 'also-not' not in out


def test_spells_equals_before_quoted_values_without_dropping_them():
    assert normalize_tts_text('`mode="safe"` and `note="[PRIVATE_EMAIL]"`') == (
        'mode equals "safe" and note equals "private email"'
    )


def test_expands_longer_terms_before_shorter():
    # HTTPS must not be partially eaten by HTTP.
    assert normalize_tts_text('Use HTTPS not HTTP.') == 'Use H T T P S not H T T P.'


def test_expands_acronyms_to_spoken_phrases():
    assert normalize_tts_text('The LLM uses NLP.') == 'The large language model uses natural language processing.'


def test_leaves_mixed_case_words_alone():
    # Single-uppercase words (ffmpeg, iPhone) tokenize cleanly and are left alone — only
    # tokens with an embedded acronym (two consecutive capitals after the first) decompose.
    assert normalize_tts_text('ffmpeg and iPhone') == 'ffmpeg and iPhone'


def test_mixed_case_embedded_acronym_is_decomposed():
    # "WebUI" shreds into letters under sentencepiece (▁We b U I); decomposing at case
    # boundaries gives a clean reading: real words lowercase, acronyms spelled out.
    assert normalize_tts_text('Open WebUI is nice.') == 'Open web U I is nice.'


def test_mixed_case_word_acronym_part_is_read_as_a_word():
    # The acronym part of "SwiftUI" spells out; the word part lowercases (CMU decides).
    import app.services.normalize as normalize_mod

    if normalize_mod._load_pronouncing() is None:
        pytest.skip('pronouncing not available in this environment')
    assert normalize_tts_text('SwiftUI feels good.') == 'swift U I feels good.'


def test_mixed_case_single_uppercase_stays_intact():
    # GitHub / TypeScript tokenize into real word pieces (▁G it H ub) — no embedded
    # acronym, so they are left untouched rather than decomposed.
    assert normalize_tts_text('GitHub and TypeScript') == 'GitHub and TypeScript'


def test_mixed_case_acronym_with_digits_keeps_everything():
    # Digits inside a mixed-case token must not be dropped ("HTML5" -> "H T M L five").
    out = normalize_tts_text('We use HTML5 now.')
    assert 'H T M L' in out and 'five' in out


def test_acronym_expansion_preserves_surrounding_numbers():
    # Acronyms expand before number expansion. IPv4 now reads as digit-per-octet words:
    # bare IPs used to be frozen raw by filename protection (which matched them first),
    # so the preprocessor's IP expander never got to run and dots reached sentencepiece.
    out = normalize_tts_text('The IP is 192.168.1.5.')
    assert 'I P' in out
    assert 'one nine two dot one six eight dot one dot five' in out


def test_lowercase_acronym_is_not_expanded():
    # "ip" (lowercase) is a normal word here, not the acronym — left alone.
    assert normalize_tts_text('the ip address') == 'the ip address'


def test_all_caps_common_word_is_read_as_a_word():
    # Real English words in all caps must be lowercased and read as a word, not spelled
    # out letter by letter ("SLOW" -> "slow", not "S L O W").
    assert normalize_tts_text('The SLOW path is fine.') == 'The slow path is fine.'


def test_all_caps_common_word_is_lowercased_fully():
    # Real words are lowercased fully (capitalization carries no pronunciation info).
    assert normalize_tts_text('NEVER do that') == 'never do that'


def test_time_markers_are_spelled_out_not_read_as_words():
    # AM/PM (and AD/BC) ARE real English words in the dictionary, but ALL-CAPS usage is a
    # time/era marker and must be spelled out — "nine AM" -> "nine A M", not "nine am".
    assert normalize_tts_text('See you at nine AM.') == 'See you at nine A M.'
    assert normalize_tts_text('Call me after five PM.') == 'Call me after five P M.'


def test_lowercase_time_marker_is_left_alone():
    # Lowercase "am" is the verb — untouched (the expansion is case-sensitive).
    assert normalize_tts_text('I am fine') == 'I am fine'


def test_word_acronym_is_read_as_a_word():
    # Word-acronyms are pronounced as a single word even though they aren't in the general
    # dictionary ("NASA" -> "nasa", not "N A S A"). Decided via the CMU Pronouncing
    # Dictionary: an initialism's entry is its letters spelled out, a word-acronym's is a
    # real pronunciation. (Skipped if pronouncing is unavailable.)
    import app.services.normalize as normalize_mod

    if normalize_mod._load_pronouncing() is None:
        pytest.skip('pronouncing not available in this environment')
    assert normalize_tts_text('NASA launched a probe.') == 'nasa launched a probe.'


def test_initialism_is_spelled_out():
    # True initialisms whose CMU entry IS their letters spelled out are read letter by
    # letter ("FBI" -> "F B I", not "fbi"). (Skipped if pronouncing is unavailable.)
    import app.services.normalize as normalize_mod

    if normalize_mod._load_pronouncing() is None:
        pytest.skip('pronouncing not available in this environment')
    assert normalize_tts_text('The FBI issued a report.') == 'The F B I issued a report.'


def test_word_acronym_fallback_without_pronouncing(monkeypatch):
    # If pronouncing is unavailable, word-acronyms fall back to letter-spelling (the
    # pre-CMU behavior) instead of being lowercased.
    import app.services.normalize as normalize_mod

    monkeypatch.setattr(normalize_mod, '_load_pronouncing', lambda: None)
    assert normalize_tts_text('NASA launched a probe.') == 'N A S A launched a probe.'


def test_all_caps_fallback_without_dictionary(monkeypatch):
    # If both dictionaries are unavailable, unknown all-caps tokens fall back to
    # letter-spelling (the pre-dictionary behavior) instead of being lowercased.
    import app.services.normalize as normalize_mod

    monkeypatch.setattr(normalize_mod, '_load_spell_checker', lambda: None)
    monkeypatch.setattr(normalize_mod, '_load_pronouncing', lambda: None)
    assert normalize_tts_text('The SLOW path') == 'The S L O W path'


# ─────────────────────────────────────────────
# Hash / mixed-alnum protection (clients strip markdown before TTS)
# ─────────────────────────────────────────────
def test_bare_git_hash_is_not_number_expanded():
    # Open WebUI strips backticks, so hashes arrive bare. They must survive number
    # expansion intact instead of becoming "sixty-eight thousand one hundred eighty-sevenab".
    out = normalize_tts_text('Commit 68187ab is pushed.')
    assert '68187ab' in out
    assert 'thousand' not in out


def test_bare_hash_range_is_not_number_expanded():
    # Each half of a range like "52c36f7..68187ab" must stay intact.
    out = normalize_tts_text('Range 52c36f7..68187ab pushed.')
    assert '52c36f7' in out and '68187ab' in out


def test_mixed_alnum_username_is_not_number_expanded():
    # "nemo404PDX" resolves to a spoken form at protection time (not frozen whole —
    # sentencepiece shreds a frozen one into subword garbage): words lowercase, acronyms
    # spelled out, digits expanded: "nemo four hundred four P D X".
    out = normalize_tts_text('Repo nemo404PDX/docker-pocket-tts updated.')
    assert 'nemo' in out and 'four hundred four' in out and 'P D X' in out


def test_pure_numbers_still_expand():
    # The hash protection must not swallow ordinary numbers.
    out = normalize_tts_text('There are 12345 files.')
    assert 'twelve thousand three hundred forty-five' in out


def test_multiple_protected_tokens_restore_cleanly():
    # Regression: two protected tokens in one text used to lose their separator via the
    # italic-underscore markdown rule, leaking literal \x02PROT..\x03 garbage into TTS.
    out = normalize_tts_text('Commit `68187ab` and range 52c36f7..68187ab pushed.')
    assert '\x02' not in out and 'PROT' not in out
    assert '68187ab' in out and '52c36f7' in out


def test_token_cap_splits_hash_dense_segment():
    # Hash-dense text can exceed pocket-tts's 50-token chunk cap well under the character
    # limit; the tokenizer pass must split it. (Skipped if the model tokenizer is absent.)
    from app.services.normalize import _count_tokens

    if _count_tokens('hello world') is None:
        pytest.skip('sentencepiece tokenizer not available in this environment')

    config = TtsPipelineConfig(segmentation='sentence', normalize=False, max_segment_chars=200)
    text = ' '.join(['68187ab'] * 30) + '.'
    segments = segment_tts_text(text, config)
    assert len(segments) > 1
    for segment in segments:
        assert _count_tokens(segment) <= 50


def test_token_cap_disabled_keeps_single_segment():
    from app.services.normalize import _count_tokens

    if _count_tokens('hello world') is None:
        pytest.skip('sentencepiece tokenizer not available in this environment')

    # Char cap high enough that only the token pass could split it.
    config = TtsPipelineConfig(
        segmentation='sentence', normalize=False, max_segment_chars=400, max_segment_tokens=None
    )
    text = ' '.join(['68187ab'] * 30) + '.'
    segments = segment_tts_text(text, config)
    assert len(segments) == 1


def test_token_cap_enabled_splits_same_text():
    from app.services.normalize import _count_tokens

    if _count_tokens('hello world') is None:
        pytest.skip('sentencepiece tokenizer not available in this environment')

    # Same text, same char cap — only the token pass differs. It must split a segment
    # that fits comfortably under 400 chars but exceeds 50 tokens.
    config = TtsPipelineConfig(
        segmentation='sentence', normalize=False, max_segment_chars=400, max_segment_tokens=50
    )
    text = ' '.join(['68187ab'] * 30) + '.'
    segments = segment_tts_text(text, config)
    assert len(segments) > 1
    for segment in segments:
        assert _count_tokens(segment) <= 50


# ─────────────────────────────────────────────
# SCREAMING_SNAKE_CASE identifiers (env vars / constants)
# ─────────────────────────────────────────────
def test_snake_case_identifier_is_resolved_per_part():
    # FALLBACK_UNKNOWN_VOICE must not be letter-spelled as one fused blob; each part is
    # resolved on its own (real words lowercase, acronyms spelled out).
    out = normalize_tts_text('Set FALLBACK_UNKNOWN_VOICE to true.')
    assert 'F A L L B A C K' not in out  # no letter-spelling of the fused blob
    assert 'fallback unknown voice' in out


@pytest.mark.parametrize('source,spoken', [
    ('INVALID_FINAL_ANSWER', 'invalid final answer'),
    ('_INVALID_FINAL_ANSWER_', 'invalid final answer'),
    ('__INVALID_FINAL_ANSWER__', 'invalid final answer'),
    ('___INVALID_FINAL_ANSWER___', 'invalid final answer'),
    ('**INVALID_FINAL_ANSWER**', 'invalid final answer'),
    (chr(96) + 'INVALID_FINAL_ANSWER' + chr(96), 'invalid final answer'),
    ('INVALID_ARGUMENTS', 'invalid arguments'),
    ('MALFORMED_NUMERIC_TEXT', 'malformed numeric text'),
    ('ERROR_HTTP2_TIMEOUT', 'error H T T P two timeout'),
    ('POCKET_TTS_CPU_2', 'pocket T T S C P U two'),
    ('tool_result_failed', 'tool result failed'),
    ('pocket_tts', 'Pocket T T S'),
    ('__docker_pocket_tts__', 'Docker Pocket T T S'),
])
def test_identifier_pronunciation(source, spoken):
    assert normalize_tts_text(f'Returned {source}.') == f'Returned {spoken}.'


def test_identifier_words_survive_missing_dictionaries(monkeypatch):
    import app.services.normalize as normalize_mod

    monkeypatch.setattr(normalize_mod, '_load_spell_checker', lambda: None)
    monkeypatch.setattr(normalize_mod, '_load_pronouncing', lambda: None)
    assert normalize_tts_text('_INVALID_FINAL_ANSWER_') == 'invalid final answer'
    assert normalize_tts_text('FBI_API_RETRIES_3') == 'F B I A P I retries three'


def test_long_dictionary_confirmed_initialism_still_spells_out(monkeypatch):
    import app.services.normalize as normalize_mod

    class Pronunciations:
        def phones_for_word(self, word):
            if word == 'naacp':
                return [' '.join(normalize_mod._LETTER_PHONEMES[c] for c in word.upper())]
            return []

    monkeypatch.setattr(normalize_mod, '_load_spell_checker', lambda: None)
    monkeypatch.setattr(normalize_mod, '_load_pronouncing', Pronunciations)
    assert normalize_tts_text('NAACP_REPORT') == 'N A A C P report'


@pytest.mark.parametrize('literal', [
    'https://example.com/INVALID_FINAL_ANSWER',
    '/tmp/INVALID_FINAL_ANSWER.log',
])
def test_identifier_normalization_does_not_rewrite_literal_references(literal):
    # URLs and unix paths stay frozen whole — the identifier rules never rewrite inside them.
    assert normalize_tts_text(f'See {literal} for details.') == f'See {literal} for details.'


@pytest.mark.parametrize('literal, spoken', [
    ('INVALID_FINAL_ANSWER.log', 'invalid final answer dot L O G'),
    ('tool_result_failed.json', 'tool result failed dot J S O N'),
])
def test_bare_identifier_filenames_are_spoken(literal, spoken):
    # Bare filenames (no path, no URL) now take the spoken filename form instead of
    # being frozen raw — see reports 885a566e/0eaeb22b for what freezing produced.
    assert normalize_tts_text(f'See {literal} for details.') == f'See {spoken} for details.'


def test_snake_case_with_acronym_part_spells_out():
    import app.services.normalize as normalize_mod

    if normalize_mod._load_pronouncing() is None:
        pytest.skip('pronouncing not available in this environment')
    # The TTS part of a SCREAMING_SNAKE_CASE identifier spells out; word parts lowercase.
    out = normalize_tts_text('POCKET_TTS_MAX_FRAMES set.')
    assert 'pocket' in out and 'T T S' in out


def test_snake_case_with_digits_keeps_them():
    # Digits inside a SCREAMING_SNAKE_CASE identifier survive for number expansion.
    out = normalize_tts_text('MAX_RETRIES_3 exceeded.')
    assert 'three' in out or '3' in out


def test_snake_case_eos_part_is_spelled_out():
    # EOS is an English word (the spellchecker knows it) but inside an identifier it must be
    # spelled out, not read as the word "eos" — whisper heard "iOS"/"Essex" from that.
    out = normalize_tts_text('FRAMES_AFTER_EOS=6 set.')
    assert 'E O S' in out


def test_assignment_equals_is_read_as_equals():
    # A raw "=" reaching sentencepiece is an unknown token and the model emits noise around
    # it (whisper heard "Essex"). Assignment/comparison equals read as "equals"; the value
    # still flows through number expansion.
    out = normalize_tts_text('FRAMES_AFTER_EOS=6 set.')
    assert 'equals' in out and 'six' in out


def test_double_equals_is_read_as_equals():
    out = normalize_tts_text('If a==b then retry.')
    assert 'a equals b' in out or ('equals' in out)


# ─────────────────────────────────────────────
# Inline code (backticked spans): symbols must not reach the model raw
# ─────────────────────────────────────────────
def test_inline_code_equals_is_read_as_equals():
    # Backticked spans freeze their content — a raw "=" reaching sentencepiece is an unknown
    # token and the model emits noise around it (whisper heard "Essex"). The equals pass must
    # run on inline-code content before it is frozen.
    out = normalize_tts_text('Set `FRAMES_AFTER_EOS=6` now.')
    assert 'equals' in out and 'six' in out
    assert '=' not in out


def test_inline_code_snake_identifier_resolves():
    # The snake-case resolver runs before the inline-code freeze, so identifiers inside
    # backticks read naturally instead of being letter-spelled as a fused blob.
    out = normalize_tts_text('Set `FALLBACK_UNKNOWN_VOICE=true` and go.')
    assert 'fallback unknown voice' in out
    assert 'equals true' in out


def test_inline_code_plus_connector_is_read_as_plus():
    # A raw "+" reaching sentencepiece is an unknown token — read it as "plus".
    out = normalize_tts_text('Use `token+download` mode.')
    assert 'plus' in out and '+' not in out


def test_inline_code_slash_between_words_is_read_as_slash():
    # A raw "/" reaching sentencepiece is <0x2F> (unknown control token) — read it as "slash".
    out = normalize_tts_text('The repo is `nemo404PDX/docker-pocket-tts`.')
    assert 'slash' in out and '/' not in out


def test_inline_code_url_stays_intact():
    # URLs inside inline code are protected whole — no "slash" injected, digits untouched.
    out = normalize_tts_text('See `https://example.com/path` for docs.')
    assert 'https://example.com/path' in out
    assert 'slash' not in out


def test_inline_code_unix_path_stays_intact():
    # Frozen unix paths keep their slashes (no "slash" injection).
    out = normalize_tts_text('The file is at `/tmp/a/b.txt`.')
    assert '/tmp/a/b.txt' in out
    assert 'slash' not in out


def test_inline_code_mixed_alnum_resolves():
    # Mixed letters+digits inside inline code resolve to a spoken form instead of being
    # frozen whole and shredded by sentencepiece ("NEMO 4DD").
    out = normalize_tts_text('The repo is `nemo404PDX`.')
    assert 'four hundred four' in out or '404' in out


def test_inline_code_number_expansion():
    # Digits inside inline code still flow through number expansion ("6" -> "six").
    out = normalize_tts_text('Set `MAX_RETRIES_3` to 5.')
    assert 'three' in out and 'five' in out


def test_mixed_alnum_model_name_resolves_to_spoken_form():
    # llama3 / gpt2 style tokens resolve at protection time (words lowercase, digits intact
    # for number expansion) instead of being frozen whole and shredded by sentencepiece.
    out = normalize_tts_text('We run llama3 locally.')
    assert 'llama' in out and ('three' in out or '3' in out)


def test_repo_path_slash_is_read_as_slash():
    # A raw "/" reaching sentencepiece is <0x2F> (unknown control token) — the model emits
    # noise around it. Slashes between words read as "slash"; both sides still resolve.
    out = normalize_tts_text('The repo is nemo404PDX/docker-pocket-tts.')
    assert 'slash' in out and 'Docker Pocket T T S' in out


def test_and_or_slash_is_read_as_comma_pause():
    # Word-word slashes are enumerations now ("seq/id/key" -> comma pauses, report
    # 4e5e6029 heard a chain of spoken "slash"s); the raw "/" must still never survive.
    out = normalize_tts_text('Use the cache or/and the fallback.')
    assert 'or, and' in out
    assert 'slash' not in out


def test_bare_url_stays_intact():
    # A bare URL is protected whole — no "slash" injected, digits untouched.
    out = normalize_tts_text('See https://example.com/path for docs.')
    assert 'https://example.com/path' in out
    assert 'slash' not in out


def test_unix_path_stays_intact():
    # Frozen unix paths keep their slashes (no "slash" injection).
    out = normalize_tts_text('The file is at /tmp/a/b.txt.')
    assert '/tmp/a/b.txt' in out
    assert 'slash' not in out


# ─────────────────────────────────────────────
# Product name (pocket-tts) spoken form
# ─────────────────────────────────────────────
def test_product_name_hyphenated_reads_as_pocket_tts():
    # "pocket-tts" is the product's own name — it reads as "Pocket T T S", NOT
    # "pocket text to speech" (the curated 'TTS' expansion) and not shredded.
    out = normalize_tts_text('This runs on pocket-tts.')
    assert 'Pocket T T S' in out
    assert 'text to speech' not in out


def test_product_name_camelcase_reads_as_pocket_tts():
    out = normalize_tts_text('PocketTTS is fast.')
    assert 'Pocket T T S' in out
    assert 'text to speech' not in out


def test_product_name_docker_prefixed_reads_as_docker_pocket_tts():
    out = normalize_tts_text('The docker-pocket-tts repo hosts it.')
    assert 'Docker Pocket T T S' in out
    assert 'text to speech' not in out


def test_product_name_in_path_is_spoken():
    # Inside a repo path the product name is still spoken — that IS its own name being
    # referenced ("nemo404PDX/docker-pocket-tts" -> ".../Docker Pocket T T S"). The docker
    # prefix must be consumed as one unit (no dangling "docker-"), and the mixed-alnum
    # username resolves to a spoken form rather than staying frozen.
    out = normalize_tts_text('Clone nemo404PDX/docker-pocket-tts now.')
    assert 'nemo' in out and 'four hundred four' in out and 'P D X' in out
    assert 'Docker Pocket T T S' in out
    assert 'text to speech' not in out


def test_product_name_longer_token_stays_filename():
    # A longer token that merely contains the name (pocket-tts-server) is NOT the product
    # name — it stays a filename, untouched.
    out = normalize_tts_text('The pocket-tts-server package loads.')
    assert 'pocket-tts-server' in out
    assert 'text to speech' not in out


# ─────────────────────────────────────────────
# Number + unit tokens (2000ms / 2000 ms) reach the unit expander
# ─────────────────────────────────────────────
def test_glued_number_unit_is_expanded():
    # "2000ms" used to be frozen by the bare-hash protection and reach TTS unexpanded;
    # now it reads as "two thousand milliseconds".
    out = normalize_tts_text('Latency was 2000ms.')
    assert 'two thousand milliseconds' in out


def test_spaced_number_unit_is_expanded():
    out = normalize_tts_text('Latency was 2000 ms.')
    assert 'two thousand milliseconds' in out


def test_glued_khz_is_expanded():
    # "24kHz" (hex-looking) must not be frozen as a hash; it reads as kilohertz.
    out = normalize_tts_text('Sample rate is 24kHz.')
    assert 'twenty-four kilohertz' in out


def test_bare_git_hash_still_protected_after_hex_fix():
    # The hex-only hash regex must still protect real git hashes (digits + a-f letters).
    out = normalize_tts_text('Commit 68187ab is pushed.')
    assert '68187ab' in out
    assert 'thousand' not in out


def test_non_hex_alnum_token_is_not_a_hash():
    # A token with non-hex letters (g-z) is NOT a git hash — it must not be frozen.
    out = normalize_tts_text('The word master stays.')
    assert 'master' in out


def test_plus_connector_glued_reads_as_plus():
    # "token+download" used to reach sentencepiece with the raw "+" (unknown token -> noise);
    # it now reads as "token plus download".
    out = normalize_tts_text('the token+download path was broken')
    assert 'token plus download' in out


def test_plus_connector_spaced_reads_as_plus():
    out = normalize_tts_text('use token + download for this')
    assert 'token plus download' in out


def test_plus_between_numbers_expands_both_sides():
    # The connector runs before number expansion, so "2+2" -> "two plus two".
    out = normalize_tts_text('so 2+2 is four.')
    assert 'two plus two' in out


def test_cpp_double_plus_is_left_alone():
    # C++ has no word char after the second "+", so it stays as-is (sentencepiece handles it).
    out = normalize_tts_text('C++ and Rust are languages')
    assert 'C++' in out
    assert 'plus' not in out


def test_plus_next_to_spoken_filename_does_not_become_plus():
    # A "+" adjacent to a filename token must not become "plus" (the connector only
    # fires between two word operands). The filename itself now reads in spoken form.
    out = normalize_tts_text('save it as my+file.txt now')
    assert 'plus' not in out
    assert 'my+file dot T X T' in out


# ─────────────────────────────────────────────
# Consonant-cluster dot tokens + bare extensions (debug-proxy reports 2026-12-05)
# ─────────────────────────────────────────────
def test_dot_prefixed_consonant_cluster_is_spelled_out():
    # "dot stt venv" fused into one blob and was heard as "Stanven"/"Stven"
    # (reports 28a43267, dd984df9, 0eaeb22b). Vowel-less segments are spelled out.
    assert normalize_tts_text('via .stt-venv:') == 'via dot S T T venv:'


def test_dot_prefixed_vowel_segments_stay_words():
    # Segments with a vowel read as words; "git" is a consonant-only exception.
    assert normalize_tts_text('.env and .git ignored') == 'dot env and dot git ignored'


def test_bare_multi_part_extension_is_spoken():
    # "reports.jsonl" was heard as "Sun will part"/"Jessilapart" (reports 885a566e,
    # 0eaeb22b): the frozen raw token reached sentencepiece with its '.' and extension.
    # Letter spelling was rejected too — jsonl is said as a word ("jayson ell").
    assert normalize_tts_text('pull reports.jsonl apart') == 'pull reports dot jayson ell apart'


def test_prose_jsonl_is_spoken_as_a_word():
    # Bare jsonl/JSONL (not inside a filename) must never reach the model as the raw
    # token or as the letter run "J S O N L" — both were rejected by ear; it is said
    # "jayson ell" in prose too.
    assert normalize_tts_text('parse the JSONL spec') == 'parse the jayson ell spec'
    assert normalize_tts_text('jsonl files here') == 'jayson ell files here'


def test_all_caps_compound_constant_is_split_into_words():
    # Reports 200eb921/7c22e428: these constants were read as alphabet recitals
    # ("I N V A L I D R E F E R E N C E"). Unknown all-caps compounds of two real
    # dictionary words are split and read as words instead.
    assert 'invalid reference' in normalize_tts_text('the INVALIDREFERENCE paths')
    assert 'source missing' in normalize_tts_text('only SOURCEMISSING qualify')
    assert 'digest mismatch' in normalize_tts_text('DIGESTMISMATCH constants')


def test_long_dotted_identifier_part_is_never_letter_spelled():
    # "engine.recovertasks" was read as R E C O V E R T A S K S (report 200eb921).
    # Dotted parts longer than five characters are code identifiers, not extensions.
    out = normalize_tts_text('engine.recovertasks replays checkpoints')
    assert 'R E C O V E R' not in out
    assert 'recover tasks' in out


def test_slash_enumeration_reads_as_comma_pause():
    # "seq/id/key/links/objects" was heard as a chain of spoken "slash"s (report
    # 4e5e6029): bare-word enumerations become comma pauses instead.
    out = normalize_tts_text('checks seq/id/key/links/objects')
    assert ' slash ' not in out
    assert 'seq, id, key, links, objects' in out


def test_brace_placeholder_arrow_and_empty_parens_are_spoken():
    # Raw {sid}, → and () reached sentencepiece as unknown tokens and were dropped or
    # garbled (reports 200eb921: "sessions/{sid}" not heard at all; 7c22e428:
    # "Storage.recover()→lines()" came out as "recovervings").
    out = normalize_tts_text('checks the sessions/{sid} marker')
    assert '{' not in out and '}' not in out
    assert 'sid' in out
    assert ' to ' in normalize_tts_text('Storage.recover()→lines() raises')


def test_three_word_compound_constant_splits_into_all_words():
    # Report e869827e: COMPACTIDENTIFIERSPEECH reached sentencepiece as an alphabet
    # recital and whisper heard a truncated "COMPACTIDENTIF". The compound splitter is
    # a word-break DP now, so constants that fuse three (or four) dictionary words are
    # split into all of them instead of being spelled out.
    out = normalize_tts_text('curated COMPACTIDENTIFIERSPEECH map')
    assert 'compact identifier speech' in out
    assert 'C O M P A C T' not in out
    # Two-word splits must keep working exactly as before (reports 200eb921/7c22e428).
    assert 'invalid reference' in normalize_tts_text('the INVALIDREFERENCE paths')


def test_dot_prefixed_jsonl_uses_the_word_form():
    # Report 57be1f37: a bare ".jsonl" was sent to the model as raw lowercase "jsonl",
    # which it cannot pronounce (whisper dropped the token). The dot-prefix path now
    # consults _EXTENSION_SPEECH, same as the filename path does.
    out = normalize_tts_text('see .jsonl config and .env files')
    assert 'dot jayson ell' in out
    assert 'dot env' in out


def test_two_char_word_tails_split_instead_of_letter_recital():
    # Report 57be1f37 (underscores stripped upstream by markdown handling): the constant
    # arrived as one all-caps run, SOURCELINEREFRE. With _COMPOUND_MIN_PART = 3 the
    # two-character RE tail had no valid dictionary segmentation, so the whole token was
    # letter-spelled. Same class as the SSHASHLISTRE/SLASHLISTRE runs from earlier reports.
    out = normalize_tts_text('SOURCELINEREFRE only matches curated extensions')
    assert 'source line ref re' in out
    assert 'S O U R C E' not in out
    assert 'slash list re' in normalize_tts_text('SLASHLISTRE letter runs')
    # Coverage still requires every part to be a real word: uncovered garbage keeps its
    # existing fallback instead of being split into nonsense.
    out2 = normalize_tts_text('XPATHS ABCDEF ZZZQ')
    assert 'X P A T H S' in out2


def test_number_ranges_and_prose_dashes_read_as_pauses():
    # Report 21158ecb: bare "lines 258–290" fell through to the PUNCT_RULES dash->comma
    # restore and came out as a comma collision ("two hundred fifty-eight,two hundred
    # ninety"); reports ae9d3b5e/62f5eb92/66324a77: spaced em-dashes restored with the
    # space kept before the comma ("subprocess , rerunning"). Ranges now read as "to",
    # matching both the ASCII-hyphen behavior of number expansion and _speak_source_line.
    out = normalize_tts_text('Real path this time \u2014 reading lines 258\u2013290 of the source.')
    assert 'time, reading' in out
    assert 'two hundred fifty-eight to two hundred ninety' in out
    assert 'subprocess, rerunning' in normalize_tts_text(
        'issue via subprocess \u2014 rerunning through the terminal path')
    # Unspaced prose dashes get canonical spacing instead of a collision.
    assert 'dash, here' in normalize_tts_text('unspaced dash\u2013here too')
    # "!=" reads as words like "=" and "==".
    out = normalize_tts_text('the check schemaversion != one passes')
    assert 'schemaversion is not equal one' in out
    # Controls: file:line ranges (consumed during protection) and ASCII-hyphen number
    # ranges keep their existing readings; IP digit-reading untouched.
    out = normalize_tts_text('see normalize.py:258\u2013290 and pages 12-16 at 192.168.1.5')
    assert 'lines two hundred fifty-eight to two hundred ninety' in out
    assert 'twelve to sixteen' in out
    assert 'one nine two dot one six eight' in out
