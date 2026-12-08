import asyncio
import json

try:
    import aiocoap.resource as resource
    from aiocoap import Context, Message, CHANGED
    HAVE_AIOCOAP = True
except Exception:
    HAVE_AIOCOAP = False

async def start_coap_server(gateway, bind_host='localhost', bind_port=5683):
    if HAVE_AIOCOAP:
        class SensorResource(resource.Resource):
            async def render_post(self, request):
                try:
                    payload = request.payload.decode('utf-8')
                    data = json.loads(payload)
                    asyncio.create_task(gateway.send(data))
                    print(f"[CoAPServer] Received from {data.get('device_id')}")
                    return Message(code=CHANGED, payload=b"ACK")
                except Exception as e:
                    print(f"[CoAPServer] Error: {e}")
                    return Message(code=CHANGED, payload=b"ERR")

        root = resource.Site()
        root.add_resource(['sensor'], SensorResource())
        print(f"[CoAPServer] Starting aiocoap server on {bind_host}:{bind_port}")
        await Context.create_server_context(root, bind=(bind_host, bind_port))
        await asyncio.get_running_loop().create_future()
    else:
        async def handle(reader, writer):
            addr = writer.get_extra_info('peername')
            while True:
                line = await reader.readline()
                if not line:
                    break
                try:
                    data = json.loads(line.decode('utf-8').strip())
                    await gateway.send(data)
                    writer.write(b"ACK\n")
                    await writer.drain()
                    print(f"[CoAPServer-fb] Received from {data.get('device_id')} at {addr}")
                except Exception as e:
                    writer.write(b"ERR\n")
                    await writer.drain()
                    print(f"[CoAPServer-fb] Bad payload: {e}")
            writer.close()
        server = await asyncio.start_server(handle, bind_host, bind_port)
        print(f"[CoAPServer-fb] Listening on {bind_host}:{bind_port} (JSON lines)")
        async with server:
            await server.serve_forever()
