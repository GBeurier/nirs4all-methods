// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#include "formula.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <functional>
#include <locale>
#include <set>
#include <sstream>
#include <stdexcept>
namespace n4m::core::mixed {
using std::string;
namespace {
[[noreturn]] void fail(const string& s, size_t pos, const string& msg) {
    size_t n = std::min<size_t>(s.size(), 80);
    // Cut before a character, never inside one.
    while (n < s.size() && n && (static_cast<unsigned char>(s[n]) & 0xC0) == 0x80)
        --n;
    throw std::invalid_argument("column " + std::to_string(pos) + " near '" + s.substr(0, n)
                                + "': " + msg);
}
[[noreturn]] void later(const string& name, size_t pos) {
    fail(
        name,
        pos,
        "recognised, not available yet (see Write a mixed model, methods/write_mixed_model.html#coverage)");
}
struct Signature {
    const char* args;
    enum { model, residual, later } use;
};
const std::map<string, Signature> functions{
#define MODEL(f, args, desc) {#f, {args, Signature::model}},
#define FIELD(f, args, desc) {#f, {args, Signature::residual}},
#define LATER(f, args) {#f, {args, Signature::later}},
#include "functions.inc"
#undef MODEL
#undef FIELD
#undef LATER
};
struct Token {
    string text;
    size_t col;
};
bool ident(const string& s) {
    return !s.empty()
           && (std::isalpha(static_cast<unsigned char>(s.front())) || s.front() == '_'
               || s.front() == '.' || s.front() == '`'
               || static_cast<unsigned char>(s.front()) >= 128);
}
class Tokens {
    std::vector<Token> tokens;
    size_t cursor = 0;
    bool residual;

public:
    explicit Tokens(const string& s, bool errors = false) : residual(errors) {
        if (s.size() > 16384)
            fail(s, 1, "formula longer than 16384 bytes");
        int depth = 0;
        for (size_t p = 0; p < s.size();) {
            size_t start = p;
            unsigned char c = static_cast<unsigned char>(s[p++]);
            if (std::isspace(c))
                continue;
            if (c == '(' && ++depth > 48)
                fail("(", p, "nesting too deep");
            if (c == ')' && --depth < 0)
                fail(")", p, "unmatched parenthesis");
            if (c == '"' || c == 39 || c == '`') {
                while (p < s.size() && s[p] != c) {
                    if (s[p] == '\\' && p + 1 < s.size())
                        p++;
                    p++;
                }
                if (p == s.size())
                    fail(s.substr(start), start + 1, "unterminated quote");
                p++;
            } else if (std::isdigit(c)
                       || (c == '.' && p < s.size()
                           && std::isdigit(static_cast<unsigned char>(s[p])))) {
                // The host can use a decimal comma. Formula numbers always use a
                // decimal point and a comma always separates arguments.
                auto digits = [&] {
                    while (p < s.size() && std::isdigit(static_cast<unsigned char>(s[p])))
                        ++p;
                };
                digits();
                if (c != '.' && p < s.size() && s[p] == '.') {
                    ++p;
                    digits();
                }
                if (p < s.size() && (s[p] == 'e' || s[p] == 'E')) {
                    ++p;
                    if (p < s.size() && (s[p] == '-' || s[p] == '+'))
                        ++p;
                    digits();
                }
            } else if (ident(s.substr(start, 1))) {
                while (p < s.size()
                       && (std::isalnum(static_cast<unsigned char>(s[p])) || s[p] == '_'
                           || s[p] == '.' || s[p] == '!'
                           || static_cast<unsigned char>(s[p]) >= 128))
                    p++;
            } else if (s.compare(start, 4, "%in%") == 0)
                p = start + 4;
            tokens.push_back({s.substr(start, p - start), start + 1});
            if (tokens.size() > 4096)
                fail(s, start + 1, "too many tokens");
        }
        if (depth)
            fail("(", s.size(), "missing closing parenthesis");
        tokens.push_back({"", s.size() + 1});
    }
    const string& peek(size_t offset = 0) const {
        return tokens[std::min(cursor + offset, tokens.size() - 1)].text;
    }
    size_t col() const {
        return tokens[cursor].col;
    }
    [[noreturn]] void error(const string& msg) const {
        if (peek() == "|")
            fail(peek(), col(), "write genotype in random instead of (1 | genotype)");
        fail(peek(), col(), msg);
    }
    string pop() {
        if (peek().empty())
            error("unexpected end of formula");
        return tokens[cursor++].text;
    }
    bool eat(const string& s) {
        if (peek() != s)
            return false;
        pop();
        return true;
    }
    void need(const string& s) {
        if (!eat(s))
            error("expected " + s);
    }
    string lhs() {
        if (eat("~"))
            return {};
        if (ident(peek()) && peek(1) == "~") {
            auto n = pop();
            pop();
            return literal(n);
        }
        return {};
    }
    string scalar() {
        string sign;
        if (peek() == "-" || peek() == "+")
            sign = pop();
        if (peek().empty() || peek() == "," || peek() == ")" || peek() == "(")
            error("expected a literal or name");
        return sign + pop();
    }
    Atom atom() {
        Atom a;
        a.column = col();
        if (!ident(peek()))
            error("expected a name, 1 or 0");
        string f = pop();
        if (f == "mv")
            later(f, a.column);
        if (!eat("(")) {
            a.label = f;
            a.name = literal(f);
            return a;
        }
        auto sig = functions.find(f);
        if (sig == functions.end())
            fail(f, a.column, "unknown function, use a variable, vm(f, K) or f:g");
        if (sig->second.use == Signature::later)
            later(f, a.column);
        if (sig->second.use == Signature::residual && !residual)
            fail(f, a.column, "available in the residual formula only, not yet for random effects");
        if (f == "str") {
            auto start = cursor;
            if (eat("form"))
                need("=");
            need("~");
            if (!ident(peek()) || peek(1) != "+")
                later(f, a.column);
            auto group = pop();
            need("+");
            auto left = pop();
            need(":");
            auto right = pop();
            if ((left == group) == (right == group) || !ident(left) || !ident(right))
                later(f, a.column);
            need(",");
            if (eat("vmodel"))
                need("=");
            need("~");
            const bool separate = eat("diag");
            if (!separate && !eat("us"))
                later(f, a.column);
            need("(");
            need("2");
            if (eat(",")) {
                if (eat("init"))
                    need("=");
                need("c");
                need("(");
                do {
                    string prefix;
                    if (peek(1) == "=") {
                        prefix = pop() + "=";
                        pop();
                    }
                    a.args["init"].push_back(prefix + scalar());
                } while (eat(","));
                need(")");
            }
            need(")");
            need(":");
            need("id");
            need("(");
            auto id = pop();
            if (id != group && !std::isdigit(static_cast<unsigned char>(id.front())))
                later(f, a.column);
            need(")");
            need(")");
            a.name = literal(left == group ? right : left);
            a.args["group"] = {literal(group)};
            if (id != group)
                a.args["size"] = {id};
            a.function = "str";
            if (separate && a.args.count("init"))
                later(f + " with init in diag", a.column);
            a.structure = separate ? "diag" : "us";
            a.label = "str(";
            for (size_t j = start; j < cursor; ++j)
                a.label += tokens[j].text;
            return a;
        }
        if (f == "dsum") {
            if (eat("form"))
                need("=");
            need("~");
            a.label = "dsum(~";
            do {
                a.label += a.inner.empty() ? "" : " + ";
                a.inner.emplace_back();
                do {
                    a.label += a.inner.back().empty() ? "" : ":";
                    a.inner.back().push_back(atom());
                    a.label += a.inner.back().back().label;
                } while (eat(":"));
            } while (eat("+"));
            need("|");
            if (!ident(peek()))
                error("expected the name of the trials");
            a.name = literal(pop());
            a.function = f;
            a.label += " | " + a.name;
            if (eat(",")) {
                if (peek() == "outer")
                    later(f + " with outer", a.column);
                if (eat("levels"))
                    need("=");
                const size_t start = cursor;
                auto one = [&] {
                    a.levels.emplace_back();
                    if (!eat("c")) {
                        a.levels.back().push_back(scalar());
                        return;
                    }
                    need("(");
                    do
                        a.levels.back().push_back(scalar());
                    while (eat(","));
                    need(")");
                };
                if (eat("list")) {
                    need("(");
                    do
                        one();
                    while (eat(","));
                    need(")");
                } else
                    one();
                a.label += ", levels = ";
                for (size_t j = start; j < cursor; ++j)
                    a.label += tokens[j].text;
            }
            if (peek() == ",")
                later(f + " with outer", a.column);
            need(")");
            a.label += ")";
            if (a.levels.size() != a.inner.size() && (a.inner.size() > 1 || !a.levels.empty()))
                fail(
                    f, a.column, "give the levels of each structure, levels = list(c(1, 3), c(2))");
            return a;
        }
        if (f == "us" && peek() == "obj" && peek(1) == "=") {
            pop();
            pop();
        }
        const bool scaled = (f == "id" || f == "idv") && (peek() == "spl" || peek() == "dev");
        const bool spread =
            (f == "diag" || f == "idh" || f == "us")
            && (peek() == "pol" || peek() == "leg" || peek() == "grp" || peek() == "mbf");
        if ((spread || scaled) && peek(1) == "(") {
            auto basis = atom();
            if (f == "us")
                basis.structure = f;
            else if (!scaled)
                basis.diagonal = true;
            if (!scaled)
                basis.label = f + "(" + basis.label + ")";
            if (eat(",")) {
                if (eat("init"))
                    need("=");
                auto& init = basis.args["init"];
                if (eat("c")) {
                    need("(");
                    do {
                        string prefix;
                        if (peek(1) == "=") {
                            prefix = pop() + "=";
                            pop();
                        }
                        init.push_back(prefix + scalar());
                    } while (eat(","));
                    need(")");
                } else
                    init.push_back(scalar());
            }
            need(")");
            return basis;
        }
        a.function = f;
        std::istringstream names(sig->second.args);
        Strings args;
        for (string name; names >> name;)
            args.push_back(name);
        size_t next = 0;
        do {
            string key;
            if (peek(1) == "=") {
                key = pop();
                pop();
            } else {
                while (next < args.size() && a.args.count(args[next]))
                    ++next;
                if (next == args.size())
                    error("too many arguments to " + f);
                key = args[next++];
            }
            if (std::find(args.begin(), args.end(), key) == args.end() || a.args.count(key))
                fail(key, a.column, "wrong or duplicate argument to " + f);
            if (ident(peek()) && peek(1) == "(" && peek() != "c") {
                if (peek() == "rep" && key == "init")
                    later(f, a.column);
                if (functions.count(peek()))
                    later(peek(), col());
                error("expected a name or literal, nested calls are not evaluated");
            }
            auto& v = a.args[key];
            if (peek() == "c" && peek(1) == "(") {
                pop();
                pop();
                do {
                    string prefix;
                    if (peek(1) == "=") {
                        prefix = pop() + "=";
                        pop();
                    }
                    v.push_back(prefix + scalar());
                } while (eat(","));
                need(")");
            } else
                v.push_back(scalar());
        } while (eat(","));
        need(")");
        if (args.empty() || !a.args.count(args[0]))
            fail(f, a.column, "missing variable");
        a.name = literal(a.arg(args[0]));
        if (f == "us" || f == "fa" || f == "rr" || f.rfind("cor", 0) == 0)
            a.structure = f;
        if (a.name == "mv")
            later(a.name, a.column);
        if (!ident(a.name) && (f.rfind("ar1", 0) == 0 || f == "id" || f == "idv"))
            fail(f, a.column, "expected a column of positions, a size is not available");
        if (!ident(a.name))
            later(f, a.column);
        a.label = f + "(";
        for (auto& k : args)
            if (a.args.count(k)) {
                if (a.label.back() != '(')
                    a.label += ",";
                if (k != args.front())
                    a.label += k + "=";
                bool vector = !a.structure.empty() && a.args[k].size() > 1;
                if (vector)
                    a.label += "c(";
                for (auto& v : a.args[k])
                    a.label += v + ",";
                a.label.pop_back();
                if (vector)
                    a.label += ")";
            }
        a.label += ")";
        if (f == "dev") {
            // A factor of its own, derived from the covariate by the caller.
            a.args["dev"] = {a.name};
            a.name = a.label;
            a.function.clear();
        }
        return a;
    }
};
using Terms = std::vector<std::vector<size_t>>;
struct ModelParser : Tokens {
    using Tokens::Tokens;
    std::vector<Atom> atoms;
    bool intercept = true;
    size_t work = 0;
    void append(Terms& t, const std::vector<size_t>& v) {
        work += v.size() + 1;
        if (work > 100000 || v.size() > 64 || t.size() >= 2048)
            error("formula expansion too large");
        if (!v.empty() && std::find(t.begin(), t.end(), v) == t.end())
            t.push_back(v);
    }
    Terms cross(const Terms& a, const Terms& b) {
        Terms result;
        for (auto& u : a)
            for (auto& v : b) {
                std::vector<size_t> w;
                std::set_union(u.begin(), u.end(), v.begin(), v.end(), std::back_inserter(w));
                append(result, w);
            }
        return result;
    }
    static int precedence(const string& s) {
        return s == "+" || s == "-"   ? 1
               : s == "*" || s == "/" ? 2
               : s == "%in%"          ? 3
               : s == ":"             ? 4
               : s == "^"             ? 5
                                      : 0;
    }
    Terms expand(int level = 1, int depth = 0, bool minus = false) {
        if (depth > 64)
            error("formula nesting too deep");
        Terms t;
        if (eat("(")) {
            t = expand(1, depth + 1, minus);
            need(")");
        } else if (eat("-"))
            t = expand(6, depth + 1, !minus);
        else if (eat("+"))
            t = expand(6, depth + 1, minus);
        else if (peek() == "0" || peek() == "1")
            intercept = (pop() == "1") != minus;
        else {
            auto a = atom();
            const auto place = [&](Atom own) {
                size_t j = 0;
                while (j < atoms.size() && atoms[j].label != own.label)
                    ++j;
                if (j == atoms.size())
                    atoms.push_back(std::move(own));
                return j;
            };
            if (a.function == "str" && a.structure == "diag") {
                // Without a covariance, two terms.
                Atom group, slope;
                group.column = slope.column = a.column;
                group.name = group.label = a.arg("group");
                slope.name = slope.label = a.name;
                if (a.args.count("size"))
                    group.args["size"] = a.args["size"];
                const size_t g = place(group), x = place(slope);
                t = {{g}, {std::min(g, x), std::max(g, x)}};
            } else
                t = {{place(std::move(a))}};
        }
        while (precedence(peek()) >= level) {
            int prec = precedence(peek());
            auto op = pop();
            if (op == "^") {
                const auto pos = col();
                double n = number(pop(), pos);
                if (n < 2 || n > 64 || n != std::floor(n))
                    error("use an integer power from 2 to 64");
                auto base = t;
                for (int j = 1; j < n; ++j)
                    t = cross(t, base);
                continue;
            }
            auto b = expand(prec + 1, depth + 1, minus != (op == "-"));
            if (op == "-") {
                for (auto& v : b)
                    t.erase(std::remove(t.begin(), t.end(), v), t.end());
            } else if (op == "+") {
                for (auto& v : b)
                    append(t, v);
            } else if (t.empty())
                continue;
            else if (op == ":")
                t = cross(t, b);
            else {
                auto all = [](const Terms& ts) {
                    std::set<size_t> s;
                    for (auto& v : ts)
                        s.insert(v.begin(), v.end());
                    return Terms{std::vector<size_t>(s.begin(), s.end())};
                };
                if (op == "%in%")
                    t = cross(t, all(b));
                else {
                    auto product = cross(op == "/" ? all(t) : t, b);
                    if (op == "*")
                        for (auto& v : b)
                            append(t, v);
                    for (auto& v : product)
                        append(t, v);
                }
            }
        }
        return t;
    }
};
struct Dual {
    double x;
    Vector d;
};
struct Arithmetic : Tokens {
    using Tokens::Tokens;
    std::map<string, size_t> index;
    Vector theta;
    Dual expression(int p = 1, int depth = 0) {
        if (depth > 64)
            error("expression nesting too deep");
        Dual a{0, Vector(theta.size())};
        if (peek() == "-" || peek() == "+") {
            bool neg = pop() == "-";
            a = expression(3, depth + 1);
            if (neg) {
                a.x = -a.x;
                for (double& d : a.d)
                    d = -d;
            }
        } else if (eat("(")) {
            a = expression(1, depth + 1);
            need(")");
        } else if (peek() == "sqrt" || peek() == "exp" || peek() == "log") {
            auto op = pop();
            need("(");
            a = expression(1, depth + 1);
            need(")");
            double y = op == "sqrt" ? std::sqrt(a.x) : op == "log" ? std::log(a.x) : std::exp(a.x);
            for (double& d : a.d)
                d *= op == "sqrt" ? 0.5 / y : op == "log" ? 1 / a.x : y;
            a.x = y;
        } else if (ident(peek()) && (peek()[0] != '.' || index.count(peek()))) {
            auto pos = col();
            string name = literal(pop());
            while (eat(":"))
                name += ":" + pop();
            if (!index.count(name))
                fail(name, pos, "unknown variance parameter, use V1, V2, ...");
            size_t j = index[name];
            a.x = theta[j];
            a.d[j] = 1;
        } else {
            const auto pos = col();
            a.x = number(pop(), pos);
        }
        while (true) {
            int q = peek() == "+" || peek() == "-"   ? 1
                    : peek() == "*" || peek() == "/" ? 2
                    : peek() == "^"                  ? 4
                                                     : 0;
            if (q < p)
                break;
            auto op = pop();
            auto b = expression(q + (op == "^" ? 0 : 1), depth + 1);
            double x = a.x, y = b.x;
            a.x = op == "+"   ? x + y
                  : op == "-" ? x - y
                  : op == "*" ? x * y
                  : op == "/" ? x / y
                              : std::pow(x, y);
            for (size_t i = 0; i < a.d.size(); ++i) {
                double u = a.d[i], v = b.d[i];
                a.d[i] = op == "+"   ? u + v
                         : op == "-" ? u - v
                         : op == "*" ? u * y + x * v
                         : op == "/" ? (u - a.x * v) / y
                                     : (u == 0 || y == 0 ? 0 : u * y * std::pow(x, y - 1))
                                           + (v == 0 ? 0 : v * a.x * std::log(x));
            }
        }
        return a;
    }
};
}  // namespace
string literal(const string& s) {
    if (s.size() >= 2 && (s.front() == '"' || s.front() == 39 || s.front() == '`'))
        return s.substr(1, s.size() - 2);
    return s;
}
double number(const string& s, size_t column) {
    std::istringstream stream(s);
    stream.imbue(std::locale::classic());
    double d;
    if (!(stream >> d) || !stream.eof() || !std::isfinite(d))
        fail(s, column, "expected finite number");
    return d;
}
Strings Atom::values(const string& key) const {
    auto it = args.find(key);
    return it == args.end() ? Strings{} : it->second;
}
string Atom::arg(const string& key, const string& fallback) const {
    auto v = values(key);
    if (v.size() > 1)
        error("expected one " + key);
    return v.empty() ? fallback : v.front();
}
void Atom::error(const string& s) const {
    fail(label.empty() ? name : label, column, s);
}
Formula parse_formula(const string& text, bool residual) {
    ModelParser parser(text, residual);
    Formula out;
    if (parser.peek() == "cbind" && parser.peek(1) == "(") {
        parser.pop();
        parser.pop();
        std::set<string> seen;
        do {
            if (!ident(parser.peek()))
                parser.error("expected a response name");
            auto name = literal(parser.pop());
            if (!seen.insert(name).second)
                parser.error("duplicate cbind response");
            out.responses.push_back(name);
        } while (parser.eat(","));
        if (out.responses.size() < 2)
            parser.error("expected several cbind responses");
        parser.need(")");
        parser.need("~");
        out.response = "cbind";
    } else
        out.response = parser.lhs();
    if (residual) {
        // A sum of products, kept as written: the order of the axes names the
        // parameters. An intercept has no meaning here.
        std::function<void()> sum = [&] {
            do {
                if (parser.eat("0") || parser.eat("1"))
                    continue;
                if (parser.eat("(")) {
                    sum();
                    parser.need(")");
                    continue;
                }
                auto& product = out.terms.emplace_back();
                do
                    product.push_back(parser.atom());
                while (parser.eat(":"));
            } while (parser.eat("+"));
        };
        sum();
        if (out.terms.empty())
            parser.error("expected a residual term");
        if (!parser.peek().empty())
            parser.error("expected + or : in the residual formula");
        return out;
    }
    auto terms = parser.expand();
    if (!parser.peek().empty())
        parser.error("expected +, :, *, /, -, ^ or %in%");
    out.intercept = parser.intercept;
    std::stable_sort(terms.begin(), terms.end(), [](auto& a, auto& b) {
        return a.size() < b.size();
    });
    size_t bytes = 0;
    for (auto& term : terms) {
        Product product;
        for (auto i : term) {
            bytes += parser.atoms[i].label.size();
            if (bytes > 1048576)
                parser.error("formula expansion too large");
            product.push_back(parser.atoms[i]);
        }
        out.terms.push_back(std::move(product));
    }
    return out;
}
Delta vpredict(const Result& fit,
               const Strings& names,
               const string& text,
               string& label,
               const std::vector<size_t>& ones) {
    Arithmetic parser(text);
    label = parser.lhs();
    parser.theta = fit.variance;
    for (size_t i : ones)
        parser.theta.insert(parser.theta.begin() + static_cast<ptrdiff_t>(i), 1);
    for (size_t i = 0; i < names.size(); ++i) {
        parser.index[names[i]] = i;
        parser.index["V" + std::to_string(i + 1)] = i;
    }
    auto value = parser.expression();
    if (!parser.peek().empty())
        parser.error("unexpected text in vpredict");
    for (auto i = ones.rbegin(); i != ones.rend(); ++i)
        value.d.erase(value.d.begin() + static_cast<ptrdiff_t>(*i));
    Delta out;
    if (variance_function(
            fit,
            [&](const Vector&, Vector& g) {
                g = value.d;
                return value.x;
            },
            out)
        != N4M_OK)
        parser.error("undefined variance expression or derivative");
    return out;
}
}  // namespace n4m::core::mixed
