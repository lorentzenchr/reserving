# Security policy

## Supported versions

Security fixes go into the latest release. Older versions are not maintained.

## Reporting a vulnerability

Please report a vulnerability privately and not in a public issue:

1. Open the
   [form for a new security advisory](https://github.com/lorentzenchr/reserving/security/advisories/new)
   of this repository, or go to the tab *Security* and click
   *Report a vulnerability*.
2. Describe the problem, the affected version and, if possible, a short example
   that reproduces it.

The report is only visible to you and to the maintainers.

## What to expect

`reserving` is maintained in spare time. You can expect a first answer within 14
days. If the report is confirmed, we work on a fix in private, publish a new
release and then disclose the vulnerability in a security advisory of this
repository, with credit to you if you wish.

## Scope

`reserving` is a library for computations on data frames. It opens no network
connections and reads no files besides the data sets that come with it.

Loading a pickled model with `pickle` can run arbitrary code. This is a
property of pickle and not a vulnerability of this package: load a pickle only
if you trust its source, see the guide on
[saving a model](https://lorentzenchr.github.io/reserving/how_to/saving/).
