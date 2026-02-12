"""Tests for text preprocessing utilities."""

import pytest

from protein_segmentator.preprocessing.text_processors import (
    concatenate_lines,
    to_lowercase,
    remove_spaces,
    collapse_spaces,
    keep_alpha_and_spaces,
    prepare_text_sequence,
    parse_fasta,
)


class TestBasicOperations:
    def test_concatenate_lines(self):
        assert concatenate_lines("hello\nworld") == "helloworld"
        assert concatenate_lines("single") == "single"

    def test_to_lowercase(self):
        assert to_lowercase("Hello World") == "hello world"

    def test_remove_spaces(self):
        assert remove_spaces("a b c") == "abc"

    def test_collapse_spaces(self):
        assert collapse_spaces("a   b  c") == "a b c"

    def test_keep_alpha_and_spaces(self):
        assert keep_alpha_and_spaces("Hello, World! 123") == "Hello World "


class TestPrepareTextSequence:
    def test_full_pipeline(self):
        result = prepare_text_sequence("Hello, World! How are you?")
        assert result == "hello world how are you"

    def test_numbers_removed(self):
        result = prepare_text_sequence("test123 data")
        assert result == "test data"


class TestFASTA:
    def test_single_entry(self):
        fasta = ">header1\nACDEFG\nHIKLMN\n"
        entries = parse_fasta(fasta)
        assert len(entries) == 1
        assert entries[0] == ("header1", "ACDEFGHIKLMN")

    def test_multiple_entries(self):
        fasta = ">seq1\nABC\n>seq2\nDEF\n"
        entries = parse_fasta(fasta)
        assert len(entries) == 2
        assert entries[0] == ("seq1", "ABC")
        assert entries[1] == ("seq2", "DEF")

    def test_empty(self):
        assert parse_fasta("") == []
