// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
#include <map>
#include <string>

#include "inference.hpp"
namespace n4m::core::mixed {
using Strings = std::vector<std::string>;
struct Atom {
    std::string name, function, label;
    size_t column = 0;
    std::map<std::string, Strings> args;
    bool diagonal = false;
    std::string structure;
    Strings values(const std::string& key) const;
    std::string arg(const std::string& key, const std::string& fallback = "") const;
    [[noreturn]] void error(const std::string&) const;
};
using Product = std::vector<Atom>;
struct Formula {
    std::string response;
    Strings responses;
    bool intercept = true;
    std::vector<Product> terms;
};
Formula parse_formula(const std::string&);
std::string literal(const std::string&);
double number(const std::string&, size_t column = 1);
Delta vpredict(
    const Result&, const Strings&, const std::string&, std::string& label, bool explicit_scale);
}  // namespace n4m::core::mixed
