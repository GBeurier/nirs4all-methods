"""Language tabs and source links for the examples on a method page."""

from __future__ import annotations

from html import escape

SOURCE = "https://github.com/GBeurier/nirs4all-methods/blob/main/"
ICONS = {
    "Python": ("python",),
    "Python · scikit-learn": ("python",),
    "R": ("r",),
    "JavaScript": ("javascript",),
    "JavaScript / WASM": ("javascript", "wasm"),
    "Rust": ("rust",),
    "GNU Octave": ("octave",),
    "Octave": ("octave",),
    "MATLAB": ("matlab",),
    "MATLAB / Octave": ("matlab", "octave"),
}
GUIDES = {
    "python": ("n4m", "bindings/python.html"),
    "r": ("n4m", "bindings/r.html"),
    "matlab": ("n4m", "bindings/matlab.html"),
    "octave": ("n4m", "bindings/matlab.html"),
    "javascript": ("@nirs4all/methods", "bindings/js.html"),
    "rust": ("n4m", "intro/getting_started.html"),
}


def language_label(language: str) -> str:
    """Use the licensed marks staged with the comparison browser."""
    icons = "".join(
        f'<img src="../_static/comparison-ui/method-languages/{icon}.svg" '
        'alt="" width="17" height="17" loading="lazy">'
        for icon in ICONS.get(language, ())
    )
    return f'<span class="method-language">{icons}{escape(language)}</span>'


def article_examples(method: dict, *, rank_method: str | None = None) -> list[dict[str, str]]:
    """Collect calls for the public entry points available to this method.

    ``signature`` is the call shown, ``declaration`` the full source signature.
    """
    from method_examples_python_js import examples as python_js
    from method_examples_r_matlab import examples as r_matlab
    from method_examples_rust import examples as rust

    examples = python_js(method) + r_matlab(method) + rust(method)
    if rank_method:
        # The two additional VariableSelect pages share the VIP declaration.
        settings = {
            "python": ("top_k=4", f'top_k=4, rank_method="{rank_method}"'),
            "r": ("top_k = 5", f'top_k = 5, rank_method = "{rank_method}"'),
            "matlab": ("'top_k', 5", f"'top_k', 5, 'rank_method', '{rank_method}'"),
            "javascript": ("top_k: 4", f'top_k: 4, rank_method: "{rank_method}"'),
            "rust": (
                'params.set_int("top_k", 4)?;',
                f'params.set_int("top_k", 4)?;\nparams.set_enum("rank_method", "{rank_method}")?;',
            ),
        }
        for example in examples:
            old, new = settings[example["lexer"]]
            if old not in example["code"]:
                raise ValueError(f"Missing VariableSelect setting in {example['language']}")
            example["code"] = example["code"].replace(old, new)
    return sorted(examples, key=lambda item: tuple(GUIDES).index(item["lexer"]))


def example_frame(examples: list[dict[str, str]]) -> str:
    """Render readable panels even without JavaScript. The browser enhances them into tabs."""
    from pygments import highlight
    from pygments.formatters import HtmlFormatter
    from pygments.lexers import get_lexer_by_name

    tabs, panels = [], []
    for example in examples:
        language = example["language"]
        key = ICONS[language][0]
        package, guide = GUIDES[example["lexer"]]
        label = language_label(language)
        tabs.append(
            f'<button type="button" role="tab" id="tab-{key}" aria-controls="panel-{key}">{label}</button>'
        )
        code = highlight(
            example["code"],
            get_lexer_by_name(example["lexer"]),
            HtmlFormatter(nowrap=True),
        )
        panels.append(
            f'<div role="tabpanel" tabindex="0" id="panel-{key}" aria-labelledby="tab-{key}">'
            f'<div class="example-tools"><strong>{label}</strong>'
            f'<a href="../{guide}">{package} guide</a>'
            '<button type="button" class="copy-example" hidden>Copy code</button></div>'
            f"<p>{escape(example['inputs'])}</p>"
            f'<div class="highlight"><pre><code>{code}</code></pre></div></div>'
        )
    return (
        '<div class="method-examples"><div role="tablist" aria-label="Example language" hidden>'
        + "".join(tabs)
        + "</div>"
        + "".join(panels)
        + "</div>"
    )


def binding_table(examples: list[dict[str, str]]) -> str:
    """Connect each call to the public declaration that supports the example."""
    rows = "".join(
        f'<tr><th scope="row">{language_label(item["language"])}</th>'
        f"<td><code>{escape(item['signature'])}</code></td>"
        f'<td><a href="{SOURCE}{escape(item["source"])}">Source</a></td></tr>'
        for item in examples
    )
    return (
        '<div class="method-scroll" tabindex="0" role="region" aria-label="Binding sources">'
        "<table><thead><tr><th>Language</th><th>Entry point</th><th>Code</th></tr></thead>"
        f"<tbody>{rows}</tbody></table></div>"
    )
