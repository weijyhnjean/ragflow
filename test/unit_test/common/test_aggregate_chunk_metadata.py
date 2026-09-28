#
#  Copyright 2026 The InfiniFlow Authors. All Rights Reserved.
#

from common.metadata_utils import aggregate_chunk_metadata, count_chunk_metadata, merge_aggregated_metadata, select_metadata_values

CONF = [
    {"key": "technology", "type": "string", "enum": ["BGP", "MPLS", "OSPF"]},
    {"key": "protocol_feature", "type": "string", "enum": []},
]


def test_string_values_accumulate_instead_of_last_one_winning():
    agg = aggregate_chunk_metadata(
        ['{"technology": "MPLS"}', '{"technology": "BGP"}', '{"technology": "MPLS"}'],
        CONF,
    )
    assert agg["technology"] == ["MPLS", "BGP"]


def test_enum_fields_keep_only_enum_values_with_canonical_spelling():
    agg = aggregate_chunk_metadata([{"technology": "mpls"}, {"technology": "Not A Tech"}], CONF)
    assert agg["technology"] == ["MPLS"]


def test_free_text_fields_are_case_deduped_and_capped_by_frequency():
    metas = [{"protocol_feature": "Route filtering"}] * 3 + [{"protocol_feature": "route filtering"}] + [{"protocol_feature": f"f{i}"} for i in range(5)]
    agg = aggregate_chunk_metadata(metas, CONF, max_free_values=2)
    assert agg["protocol_feature"][0] == "Route filtering"
    assert len(agg["protocol_feature"]) == 2


def test_llm_error_strings_are_ignored():
    agg = aggregate_chunk_metadata(["**ERROR**: QUOTA_EXCEEDED - no credits remaining", '{"technology": "OSPF"}', None, ""], CONF)
    assert agg == {"technology": ["OSPF"]}


def test_merge_unions_with_existing_and_keeps_structured_fields():
    existing = {"technology": "BGP", "outline": [{"title": "Ch1", "depth": 0}]}
    merged = merge_aggregated_metadata(existing, {"technology": ["MPLS", "bgp"]}, CONF)
    assert merged["technology"] == ["BGP", "MPLS"]
    assert merged["outline"] == [{"title": "Ch1", "depth": 0}]


def test_min_ratio_and_placeholders_keep_doc_values_selective():
    metas = [{"technology": "MPLS"}] * 18 + [{"technology": "BGP"}] + [{"technology": "None"}]
    conf = CONF + [{"key": "platform", "type": "string", "enum": ["MX", "Not Specified"]}]
    agg = aggregate_chunk_metadata(metas + [{"platform": "Not Specified"}], conf, min_ratio=0.05, drop_values=("None", "Not Specified"))
    assert agg == {"technology": ["MPLS"]}


def test_single_option_enum_is_exempt_from_min_ratio():
    conf = [{"key": "vendor", "type": "string", "enum": ["Juniper"]}]
    agg = aggregate_chunk_metadata([{"vendor": "Juniper"}] + [{}] * 99, conf, min_ratio=0.05)
    assert agg == {"vendor": ["Juniper"]}


def test_counts_from_sub_tasks_add_up_to_whole_document_selection():
    # 2 sub-tasks: BGP is 2/20 overall (10%) although only 2/10 in the second one
    a = [{"technology": "MPLS"}] * 10
    b = [{"technology": "BGP"}] * 2 + [{"technology": "MPLS"}] * 8
    ta, ca, _ = count_chunk_metadata(a, CONF)
    tb, cb, _ = count_chunk_metadata(b, CONF)
    total = ta + tb
    counts = {"technology": {k: ca["technology"].get(k, 0) + cb["technology"].get(k, 0) for k in {"MPLS", "BGP"}}}
    assert select_metadata_values(total, counts, CONF, min_ratio=0.15) == {"technology": ["MPLS"]}
    assert select_metadata_values(total, counts, CONF, min_ratio=0.05) == {"technology": ["MPLS", "BGP"]}
