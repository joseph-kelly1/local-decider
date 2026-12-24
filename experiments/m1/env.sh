# Uses the engine already installed for M0 and keeps projects out of the repo's tracked files.
M1="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LOCAL_DECIDER_HOME="$M1/data/home" LOCAL_DECIDER_ENGINE="${LOCAL_DECIDER_ENGINE:-$M1/../m0/venv-fast/bin/python}" PYTHONPATH="$M1/../.."
