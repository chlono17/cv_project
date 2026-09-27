"""§7.1 檢查程式的單元測試：python tests/test_sentence.py（不需要 pytest）"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aslcv.sentence import check, expand, is_question  # noqa: E402


def ok(sentence, glosses):
    return check(sentence, glosses.lower().split())[0]


def test_expand():
    for a, b in [("I don't", "i do not"), ("She doesn't", "she does not"), ("I can't", "i can not"),
                 ("I cannot", "i can not"), ("I won't", "i will not"), ("It isn't", "it is not"), ("I'm", "i am"),
                 ("It's", "it is"), ("I'll", "i will"), ("You're", "you are"), ("I've", "i have"), ("I'd", "i would"),
                 ("What's", "what is"), ("I don’t", "i do not"), ("mother's", "mother's")]:
        assert expand(a) == b, (a, expand(a), b)


def test_contractions_pass():
    assert ok("No, I don't want candy.", "NO WANT CANDY")
    assert ok("No, I do not want candy.", "NO WANT CANDY")
    assert ok("She doesn't like pizza.", "LIKE PIZZA")
    assert ok("I can't help.", "HELP")
    assert ok("I won't go to school.", "GO SCHOOL")
    assert ok("I'm going to work.", "GO WORK")
    assert ok("It's time for school.", "SCHOOL TIME")
    assert ok("I'll drink later.", "DRINK LATER")
    assert ok("What's the time?", "WHAT TIME")


def test_dummy_subject_there():
    assert ok("There is no time.", "NO TIME")
    assert ok("There's no time.", "NO TIME")
    assert not ok("There is no big time.", "NO TIME")          # 仍不可加內容詞
    assert not ok("Is there time?", "TIME")                    # 沒疑問詞仍不可問句


def test_rules_unchanged():
    assert not ok("I need a doctor.", "WANT DOCTOR")            # 換掉確認詞
    assert not ok("I want a big pizza.", "WANT PIZZA")          # 加內容詞
    assert not ok("Do you want pizza?", "WANT PIZZA")           # 沒疑問詞不可問句
    assert not ok("Don't you want pizza?", "WANT PIZZA")
    assert ok("What do you want?", "WHAT WANT")
    assert ok("My mother likes pizza.", "MOTHER LIKE PIZZA")
    assert ok("Who is going to school?", "WHO GO SCHOOL")
    assert ok("My mother's dog eats.", "MOTHER DOG EAT")        # 所有格 's 保留
    assert is_question("Does the dog eat")                      # 助動詞開頭 = 問句
    assert not is_question("The dog eats.")



def test_no_by_not():
    assert ok("I do not like apples.", "NO LIKE APPLE")
    assert ok("I don't like apples.", "NO LIKE APPLE")
    assert ok("No, I don't like apples.", "NO LIKE APPLE")
    assert ok("I don't want candy.", "NO WANT CANDY")
    assert ok("I do not have time.", "NO TIME")
    assert not ok("I like apples.", "NO LIKE APPLE")            # 否定不見了要擋
    # 已知限制（原本規則就有，這次沒改）：not 是允許補的助動詞，所以沒有 NO 也能加否定
    assert ok("I do not like apples.", "LIKE APPLE")
    assert not ok("I do not want.", "NO WANT CANDY")            # 缺 CANDY 仍要擋


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print("ok", name)
