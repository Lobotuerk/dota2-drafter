"""Compatibility entry point for the documented pub auxiliary export command."""

from export_pub_drafter import main


if __name__ == "__main__":
    main(require_export_flag=True)
