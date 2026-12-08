#!/usr/bin/env bash
# Vast instance only: serve the FiftyOne viewer (D16) as a supervisor service behind the portal's
# token auth on external port 10100 (internal 15151). Build the dataset first:
#   FIFTYONE_DO_NOT_TRACK=true uv run --with fiftyone python scripts/fiftyone_app.py build
set -euo pipefail
cat > /opt/supervisor-scripts/fiftyone.sh <<'SH'
#!/bin/bash
utils=/opt/supervisor-scripts/utils
. "${utils}/logging.sh"
. "${utils}/cleanup_generic.sh"
. "${utils}/environment.sh"
. "${utils}/exit_serverless.sh"
. "${utils}/exit_portal.sh" "FiftyOne"
export FIFTYONE_DO_NOT_TRACK=true
cd /workspace/Maritime-Target-Detection
pty /usr/local/bin/uv run --with fiftyone python scripts/fiftyone_app.py serve --port 15151 2>&1
SH
chmod +x /opt/supervisor-scripts/fiftyone.sh
sed -e 's/program:tensorboard/program:fiftyone/' -e 's#tensorboard.sh#fiftyone.sh#' \
    -e 's/^startsecs=5/startsecs=20/' /etc/supervisor/conf.d/tensorboard.conf > /etc/supervisor/conf.d/fiftyone.conf
python3 -c "
import yaml; p='/etc/portal.yaml'; d=yaml.safe_load(open(p))
d['applications']['FiftyOne']={'hostname':'localhost','external_port':10100,'internal_port':15151,'open_path':'/','name':'FiftyOne'}
yaml.safe_dump(d, open(p,'w'), sort_keys=False)"
supervisorctl reread && supervisorctl update && supervisorctl restart caddy
echo "FiftyOne: http://${PUBLIC_IPADDR}:${VAST_TCP_PORT_10100}/ (portal token), or the portal's FiftyOne link"
