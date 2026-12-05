from eval_core import CLASSES, UNPARSEABLE, answer_text, summarize, to_label

def test_exact_labels_map_to_themselves():
    for c in CLASSES:
        assert to_label(c) == c

def test_co_infection_is_not_collapsed():
    assert to_label("Brown rust + Yellow rust") == "Brown rust + Yellow rust"
    assert to_label("Yellow rust and brown rust") == "Brown rust + Yellow rust"   # order-independent
    assert to_label("Brown rust") != "Brown rust + Yellow rust"

def test_synonyms():
    assert to_label("Stripe rust (Puccinia striiformis)") == "Yellow rust"
    assert to_label("leaf rust") == "Brown rust"

def test_unknown_is_unparseable_not_guessed():
    assert to_label("I cannot determine the disease") == UNPARSEABLE
    assert to_label("Stem rust + Leaf blight") == UNPARSEABLE      # not one of the 9 classes

def test_answer_section_extraction():
    out = "[Answer]\nStem rust\n\n[Classification]\nPuccinia graminis\n[Reasoning]\nyellow rust is absent"
    assert answer_text(out) == "Stem rust"
    assert to_label(answer_text(out)) == "Stem rust"               # reasoning text is ignored

def test_unparseable_counts_as_wrong():
    s = summarize(["Healthy", "Stem rust"], ["Healthy", UNPARSEABLE])
    assert s["accuracy"] == 0.5 and s["unparseable"] == 1

def test_partial_credit_for_co_infection():
    s = summarize(["Brown rust + Yellow rust"], ["Brown rust"])
    assert s["co_infection_exact_accuracy"] == 0 and s["co_infection_jaccard"] == 0.5
