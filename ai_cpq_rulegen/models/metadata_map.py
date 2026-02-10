"""
MetadataMap model for storing Salesforce object metadata keyed by API name.

This model represents a flat map of all fetched Salesforce object describe
metadata, used for recursive field resolution in rule conditions.
"""

from pydantic import Field, RootModel
from typing import Any

from .object_metadata import ObjectMetadata, parse_salesforce_metadata


class MetadataMap(RootModel[dict[str, ObjectMetadata]]):
    """
    A flat map of Salesforce object metadata keyed by object API name.

    Example:
        {
            "Quote__c": ObjectMetadata(...),
            "Account": ObjectMetadata(...),
            "Contact": ObjectMetadata(...)
        }
    """

    root: dict[str, ObjectMetadata] = Field(
        default_factory=dict, description="Map of object API names to their metadata"
    )

    def __getitem__(self, key: str) -> ObjectMetadata:
        return self.root[key]

    def __contains__(self, key: object) -> bool:
        return key in self.root

    def __len__(self) -> int:
        return len(self.root)

    def get(
        self, key: str, default: ObjectMetadata | None = None
    ) -> ObjectMetadata | None:
        """Get metadata for an object, with optional default."""
        return self.root.get(key, default)

    def keys(self) -> list[str]:
        """Return list of object API names."""
        return list(self.root.keys())

    def values(self) -> list[ObjectMetadata]:
        """Return list of ObjectMetadata instances."""
        return list(self.root.values())

    def items(self) -> list[tuple[str, ObjectMetadata]]:
        """Return list of (name, metadata) tuples."""
        return list(self.root.items())


def parse_metadata_map(raw_map: dict[str, Any] | None) -> MetadataMap:
    """
    Parse a raw metadata map (from frontend) into a typed MetadataMap.

    The raw_map is expected to be a dict where keys are object API names
    and values are raw Salesforce describe results.

    Args:
        raw_map: Dict of object API name -> raw Salesforce describe JSON

    Returns:
        MetadataMap with parsed ObjectMetadata for each object
    """
    if raw_map is None:
        return MetadataMap(root={})

    parsed: dict[str, ObjectMetadata] = {}

    for obj_name, raw_describe in raw_map.items():
        if isinstance(raw_describe, dict):
            try:
                parsed[obj_name] = parse_salesforce_metadata(raw_describe)
            except (KeyError, ValueError, TypeError):
                # Skip objects that fail to parse
                continue
        elif isinstance(raw_describe, ObjectMetadata):
            # Already parsed
            parsed[obj_name] = raw_describe

    return MetadataMap(root=parsed)
