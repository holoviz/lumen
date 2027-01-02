# Notebook

The notebook API: `lumen.read`, asking questions, answers, chats, checks and settings. [Notebook API](../notebook.md) explains how the pieces work together.

::: lumen.notebook
    options:
      show_root_heading: true
      show_source: false
      members:
        - read
        - ask
        - aask
        - ask_many
        - aask_many
        - chat
        - configure
        - clear_cache
        - Answer
        - Answers
        - Chat
        - CheckResult
        - Overview
      inherited_members:
        - chart
        - code
        - compile
        - data
        - ds
        - explore
        - export
        - gdf
        - map
        - to_cell
        - to_file
        - to_vega
        - tweak

::: lumen.notebook.testing
    options:
      show_root_heading: true
      show_source: false
      members:
        - cassette
        - record
        - ReplayModel
        - MissingRecording
