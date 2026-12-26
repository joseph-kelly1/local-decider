#!/bin/bash
# batch.sh <file with commands> : borrows the graphics cards for one batch of tests and loads Gemma again afterwards
cd "$(dirname "$0")"; exec ../deberta/borrow.sh bash "$PWD/$1"
