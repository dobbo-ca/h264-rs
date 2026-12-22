# 0002: Profile 88 (Extended)

Status: accepted (M1d).

## Decision

Streams with profile_idc 88 are decoded when they use no Extended-only syntax. The syntax that
is Extended-only gives `Error::Unsupported`:

- data partitioning (NAL unit types 2 to 4): `Unsupported("data partitioning")`;
- SP and SI slices: `Unsupported("SP/SI slice")`;
- slice groups (FMO/ASO): `Unsupported("FMO")`.

Everything else that profile 88 allows (I, P and B slices, CAVLC, weighted prediction, direct
prediction) is the same syntax as Main and is decoded as such. The decoder goes on at the next
picture after one of these errors.

## Why

An Extended stream that only uses Main-compatible syntax is a valid input to the Main decoding
process, and the conformance suite has such streams. The Extended-only tools need decoding
processes (partition recombination, SP/SI transform-domain prediction) that milestone 1 does not
build, so rejecting them explicitly is better than decoding them wrongly.
