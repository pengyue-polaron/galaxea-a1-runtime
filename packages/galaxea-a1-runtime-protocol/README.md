# Galaxea A1 Runtime Protocol

`galaxea-a1-runtime-protocol` is the lightweight, hardware-free distribution
shared by the Galaxea A1 Runtime service and its clients. It contains only the
versioned Protobuf schema, generated stubs, scalar DTO/contracts, endpoint
validation, codecs, and thin gRPC client.

```bash
python -m pip install galaxea-a1-runtime-protocol
```

The server, command lease, and watchdog live in the `galaxea-a1-runtime`
repository. The protocol package is developed and released from the same repository.
