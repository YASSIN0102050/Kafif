import asyncio

from core.engine import BasiraEngine


async def main() -> None:
    engine = BasiraEngine()
    result = await engine.submit_realtime("demo", asyncio.sleep(0, result=123))
    print(result)
    engine.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
