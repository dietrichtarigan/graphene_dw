import sys

from graphene_dw.cli import main


if __name__ == "__main__":
    raise SystemExit(main(["sweep", *sys.argv[1:]]))
