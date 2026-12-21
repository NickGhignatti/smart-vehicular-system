"""Connection to the CARLA server and lifecycle of one simulation run."""

import logging

import carla

log = logging.getLogger(__name__)


class CarlaSession:
    """Context manager owning the client, the world settings and every spawned actor.

    On exit it stops sensors, destroys tracked actors and restores the original world
    settings, so an interrupted run never leaves the (shared) server stuck in
    synchronous mode waiting for ticks that will never come.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.client = None
        self.world = None
        self._original_settings = None
        self._actors = []

    def __enter__(self):
        try:
            self._connect()
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def _connect(self):
        self.client = carla.Client(self.cfg.host, self.cfg.port)
        self.client.set_timeout(self.cfg.timeout)

        client_version = self.client.get_client_version()
        server_version = self.client.get_server_version()
        log.info("Connected to %s:%d (client %s, server %s)",
                 self.cfg.host, self.cfg.port, client_version, server_version)
        if client_version != server_version:
            log.warning("Client/server version mismatch: %s vs %s", client_version, server_version)

        self.world = self.client.get_world()
        town = self.cfg.town
        if town and not self.world.get_map().name.endswith(town):
            log.info("Loading map %s", town)
            self.world = self.client.load_world(town)
        log.info("Map: %s", self.world.get_map().name)

        self._original_settings = self.world.get_settings()
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = self.cfg.fixed_delta_seconds
        self.world.apply_settings(settings)
        log.info("Synchronous mode on, dt=%.3fs", self.cfg.fixed_delta_seconds)

    @property
    def spectator(self):
        return self.world.get_spectator()

    def track(self, actor):
        """Register an actor for cleanup and return it."""
        self._actors.append(actor)
        return actor

    def tick(self):
        """Advance the simulation one step and return the new frame id."""
        return self.world.tick(self.cfg.timeout)

    def close(self):
        # Reverse order: sensors were spawned after (and attached to) their vehicles.
        for actor in reversed(self._actors):
            if isinstance(actor, carla.Sensor):
                try:
                    actor.stop()
                except RuntimeError:
                    pass
            try:
                actor.destroy()
            except RuntimeError:
                pass
        if self._actors:
            log.info("Destroyed %d actors", len(self._actors))
        self._actors = []

        if self._original_settings is not None and self.world is not None:
            try:
                self.world.apply_settings(self._original_settings)
                log.info("Original world settings restored")
            except RuntimeError as err:
                log.error("Could not restore world settings: %s", err)
            self._original_settings = None
