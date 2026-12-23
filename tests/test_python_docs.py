from krd_ai.python_docs import extract_python_examples, validate_docs_url


def test_extracts_only_explicit_python_code_blocks():
    html = """
    <html><body>
      <div class="highlight-python notranslate">
        <div class="highlight"><pre>def square(x):
    return x * x</pre></div>
        <div class="highlight"><pre>def cube(x):
    return x ** 3</pre></div>
      </div>
      <div class="highlight-console notranslate">
        <div class="highlight"><pre>&gt;&gt;&gt; print('not source')</pre></div>
      </div>
      <pre>unmarked example = True</pre>
    </body></html>
    """
    assert extract_python_examples(html) == [
        "def square(x):\n    return x * x",
        "def cube(x):\n    return x ** 3",
    ]


def test_skips_interactive_python_sessions():
    html = """
    <div class="highlight-python"><pre>&gt;&gt;&gt; 2 + 2
4</pre></div>
    """
    assert extract_python_examples(html) == []


def test_url_allowlist_accepts_only_official_https_python_docs():
    assert validate_docs_url("https://docs.python.org/3/tutorial/index.html")
    assert validate_docs_url("https://docs.python.org/3.14/tutorial/index.html")
    assert not validate_docs_url("http://docs.python.org/3/tutorial/index.html")
    assert not validate_docs_url("https://example.com/3/tutorial/index.html")
    assert not validate_docs_url("https://docs.python.org.evil.test/3/index.html")
    assert not validate_docs_url("https://docs.python.org/2/tutorial/index.html")
    assert not validate_docs_url("https://docs.python.org/3evil/tutorial/index.html")
