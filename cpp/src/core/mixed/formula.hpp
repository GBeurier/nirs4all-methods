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
    // dsum: the structures and the levels of the trials that each one describes,
    // every trial when there are none.
    std::vector<std::vector<Atom>> inner;
    std::vector<Strings> levels;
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
Formula parse_formula(const std::string&, bool residual = false);
std::string literal(const std::string&);
double number(const std::string&, size_t column = 1);
// `ones` are the places, in order, of the names whose parameter is fixed at one.
Delta vpredict(const Result&,
               const Strings&,
               const std::string&,
               std::string& label,
               const std::vector<size_t>& ones = {});
}  // namespace n4m::core::mixed
