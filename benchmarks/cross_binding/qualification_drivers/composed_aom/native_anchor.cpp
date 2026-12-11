// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#define main staged_aom_example_main
#include "qualify_staged_aom_c.cpp"
#undef main

extern "C" Controller* n4m_staged_anchor_create() {
    try { return new Controller; } catch (const std::exception&) { return nullptr; }
}

extern "C" void n4m_staged_anchor_destroy(Controller* controller) {
    delete controller;
}

extern "C" DagMlStatusCode n4m_staged_anchor_invoke(
    Controller* controller, DagMlBytesView input, DagMlBytesView* reply
) {
    return Controller::invoke(controller, input, reply);
}
