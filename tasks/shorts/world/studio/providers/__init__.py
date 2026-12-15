"""Model backends behind one interface.

``base`` defines the request type and the ``Provider`` protocol; each other
module is one backend. Only ``studio.gateway`` calls a provider directly.
"""
