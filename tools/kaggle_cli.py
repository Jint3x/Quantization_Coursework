"""Run the official Kaggle CLI from the agent container.

The Kaggle API token is not stored in this repo or in any environment
variable: the container's network proxy adds it as an
`Authorization: Bearer` header to requests for api.kaggle.com.
The CLI normally checks a token by sending it in a request *body*
(token introspection), which the proxy cannot fill in, so this wrapper
skips that check and supplies the username directly.

Usage:  python -I tools/kaggle_cli.py <normal kaggle CLI arguments>
e.g.    python -I tools/kaggle_cli.py kernels list --mine
"""
import os
import sys

os.environ.setdefault("KAGGLE_API_TOKEN", "KGAT_proxy_injected")  # placeholder, replaced by the proxy
USERNAME = os.environ.get("KAGGLE_USERNAME", "jint3x")

import contextlib  # noqa: E402
import io  # noqa: E402

# Importing the package runs one sign-in attempt before the patch below exists;
# it fails harmlessly and prints help text, so silence it.
with contextlib.redirect_stdout(io.StringIO()):
    from kaggle.api.kaggle_api_extended import KaggleApi  # noqa: E402

KaggleApi._introspect_token = lambda self, token: USERNAME

from kaggle.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
