// Modified for qwengine from cinference:src/serve/translate.h @ 383e5db. See NOTICE.
// qwengine changes: no media acquisition; prefix reuse is always requested (snapshot reuse).
#pragma once

// Adapter between the wire-independent protocol request and the public engine API.

#include "qwengine/types.h"
#include "serve/request.h"
#include "serve/serve_options.h"

namespace qwengine::serve {

struct ResolvedPromptSemantics {
    std::optional<bool> enable_thinking;
    std::optional<qwengine::ReasoningEffort> reasoning_effort;
    std::optional<bool> preserve_thinking;
    bool disable_thinking_control = false;
    std::string chat_template_kwargs_json;
};

ResolvedPromptSemantics resolve_prompt_semantics(const GenerationRequest& req,
                                                 const ServeOptions& server);

qwengine::PromptInput to_prompt_input(const GenerationRequest& req,
                                    const ResolvedPromptSemantics& semantics);

// Public request options (output budget, thinking, stop policy, sampler). The sampler is
// resolved from the request's SamplingParams over the server overrides; --greedy forces exact
// argmax. An omitted seed becomes a fresh random seed per request.
qwengine::RequestOptions to_request_options(const GenerationRequest& req, const ServeOptions& server,
                                          const ResolvedPromptSemantics& semantics);

} // namespace qwengine::serve
