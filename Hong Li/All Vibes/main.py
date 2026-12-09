"""Sign Off launcher.

    python main.py                                        the main menu (Learn / Multiplayer / Digital Friend)
    python main.py --mode solo [--bots 3]                 offline: local room, optional bots
    python main.py --mode solo --match sprint --minutes 2 offline sprint (most words in 2 min)
    python main.py --mode battle --name Ana [--server ROOMCODE or ws://host:8765]
    python main.py --mode friend                          chat with your Digital Friend (friend.py)
    python main.py --mode classic                         the original pygame trainer (game.py)

Start a server for battle mode first:  python network/server.py --bots 5
Options: --camera N | --layout layout_config.json | --theme FESTIVAL|WINTER|AUTUMN|CYBER_DARK|NEON_ARCADE|CLEAN_SLATE
"""
from __future__ import annotations

import argparse
import sys

import config
from ui import toolkit as ui


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["menu", "solo", "battle", "friend", "classic"], default="menu")
    ap.add_argument("--name", default=None, help="defaults to the name saved in the menu")
    ap.add_argument("--server", default="ws://localhost:8765", help="room code or ws://host:port")
    ap.add_argument("--bots", type=int, default=3, choices=range(0, 10), metavar="0-9",
                    help="solo mode only: offline bot opponents")
    ap.add_argument("--difficulty", choices=["easy", "medium", "hard"], default="medium",
                    help="solo mode: bot skill")
    ap.add_argument("--bot-speed", type=float, default=None, help="override the difficulty preset")
    ap.add_argument("--match", choices=["survival", "sprint"], default="survival",
                    help="solo mode: survival (last one standing) or sprint (most words)")
    ap.add_argument("--minutes", type=float, default=2.0, help="sprint length (solo mode)")
    ap.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    ap.add_argument("--layout", default=str(config.LAYOUT_PATH))
    ap.add_argument("--theme", choices=list(ui.THEMES), default=None,
                    help="look of every screen (default: the one picked in Settings)")
    args = ap.parse_args(argv)
    args.theme = args.theme or config.THEME

    from game.learn import ensure_assets
    ensure_assets()

    if args.mode == "menu":
        from game import menu
        menu.Menu(camera_index=args.camera, layout_path=args.layout, theme=args.theme).run()
        return

    name = args.name or config.PLAYER_NAME
    if args.mode == "friend":
        from friend import chat as friend
        friend.run(name=name, camera_index=args.camera, theme=args.theme)
        return
    if args.mode == "classic":
        from game import learn as game
        sys.argv = [sys.argv[0], "--camera", str(args.camera)]
        game.main()
        return

    from game import multiplayer as multiplayer_ui
    if args.mode == "solo":
        from network import server
        speed = args.bot_speed if args.bot_speed is not None else server.BOT_SPEEDS[args.difficulty]
        client = multiplayer_ui.LocalClient(name, bots=args.bots, bot_speed=speed,
                                            match_mode=args.match, duration=args.minutes * 60)
    else:
        from network.client import NetworkClient
        from network.client import join_url
        url = join_url(args.server)
        if url is None:
            sys.exit(f"--server: not a room code or address: {args.server}")
        client = NetworkClient(url, name=name)
    multiplayer_ui.run(client, camera_index=args.camera, layout_path=args.layout,
                       theme=args.theme, mode=args.mode)


if __name__ == "__main__":
    main()
