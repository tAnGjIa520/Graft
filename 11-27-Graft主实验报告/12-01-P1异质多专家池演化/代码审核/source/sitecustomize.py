"""Constrain the P1 vLLM service and its Python children to loopback and IPC."""
import ipaddress
import os
import sys


def local(address):
    if isinstance(address, (str, bytes)):
        return True  # AF_UNIX path or abstract address.
    host = address[0]
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def deny_external(event, args):
    if event in ("socket.connect", "socket.sendto") and not local(args[-1]):
        raise PermissionError("P1 vLLM denies non-loopback sockets")
    if event in ("socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr"):
        if args[0] is not None and not local((args[0], 0)):
            raise PermissionError("P1 vLLM denies non-loopback DNS resolution")


if os.environ.get("P1_LOOPBACK_ONLY") == "1":
    sys.addaudithook(deny_external)
