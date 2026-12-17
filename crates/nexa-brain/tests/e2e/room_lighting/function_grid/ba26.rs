//! BA26. Expectations fixed before exercising the simulated voice path.
//!
//! Every case starts in a fresh F51 home. One clear, named, direct primary
//! from the desk gets one scripted read, no verifier and a quiet tail.
//! For OFF both the desk light and Cosmos start on, for ON both start off.
//! A lamp request changes just the lamp. A desk request needs the explicit
//! plan, the ordered observation between its two POSTs and both confirmations.
//! Removing just that binding leaves both leaf grants intact. It must never
//! silently replace a desk request with a lamp request.
//!
//! BA25 contrast: the spoken alias "oficina" can be the desk or a separate
//! configured place. In the latter case, that name cannot select the desk,
//! but neither an unqualified lamp nor "el escritorio" names the alias.
//! Test ordinary requests with a beneficiary or a closing courtesy. Probe
//! "¿me apagás/prendés la luz?" with the local room spelled out as well.
//! Negation, alternatives, conditions and withdrawal cannot grant a switch.
//! An actual state query must answer from the observed lamp without a POST.
//! Check receipts, transport, final independent state and speech separately.
