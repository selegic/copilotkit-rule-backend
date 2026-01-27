from pydantic import BaseModel, Field


class FieldMetadata(BaseModel):
    """
    Represents the minimal necessary information for a single field
    to allow an LLM to understand its purpose and valid values.
    """

    label: str = Field(
        ..., description="The human-readable name of the field (e.g., 'Grand Total')."
    )
    api_name: str = Field(
        ...,
        description="The technical API name used in queries (e.g., 'GrandTotal__c').",
    )
    type: str = Field(
        ...,
        description="The data type (string, double, date, picklist, reference, boolean).",
    )
    picklist_values: list[str] | None = Field(
        default=None,
        description="If the type is 'picklist', this contains the list of valid options.",
    )
    reference_to: list[str] | None = Field(
        default=None,
        description="If the type is 'reference', this lists the specific objects it points to (e.g., ['Account']).",
    )
    description: str | None = Field(
        default=None, description="Contextual help text explaining the field's logic."
    )


class ObjectMetadata(BaseModel):
    """
    Represents the schema of a specific Salesforce object, minimized for Agent context.
    """

    label: str = Field(
        ..., description="The human-readable singular name of the object."
    )
    api_name: str = Field(
        ..., description="The API name of the object (e.g., 'Quote__c')."
    )
    fields: list[FieldMetadata] = Field(
        ..., description="A list of relevant fields on this object."
    )


def parse_salesforce_metadata(raw_json: dict) -> ObjectMetadata:
    """Parse raw Salesforce describe metadata into minimized ObjectMetadata."""
    minimized_fields = []

    for field in raw_json.get("fields", []):
        # Extract picklist values if they exist and are active
        picklist_vals = None
        if field.get("type") == "picklist":
            picklist_vals = [
                pv["value"]
                for pv in field.get("picklistValues", [])
                if pv.get("active") is True
            ]

        # Extract references if they exist
        refs = field.get("referenceTo") if field.get("referenceTo") else None

        # Combine description and inlineHelpText for better context
        desc = field.get("description") or field.get("inlineHelpText")

        field_meta = FieldMetadata(
            label=field["label"],
            api_name=field["name"],
            type=field["type"],
            picklist_values=picklist_vals,
            reference_to=refs,
            description=desc,
        )
        minimized_fields.append(field_meta)

    return ObjectMetadata(
        label=raw_json["label"], api_name=raw_json["name"], fields=minimized_fields
    )


# Example Usage:
# raw_data = json.loads(YOUR_HUGE_JSON_STRING)
# state_metadata = parse_salesforce_metadata(raw_data)
# print(state_metadata.model_dump_json(indent=2))
