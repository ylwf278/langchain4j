package dev.langchain4j.internal;

import static dev.langchain4j.internal.Utils.isNullOrEmpty;
import static java.util.function.Predicate.not;

import com.fasterxml.jackson.core.JsonFactory;
import com.fasterxml.jackson.core.JsonParser;
import com.fasterxml.jackson.core.JsonToken;
import dev.langchain4j.Internal;
import dev.langchain4j.exception.ToolArgumentsException;
import java.io.IOException;
import java.lang.reflect.Type;
import java.math.BigDecimal;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.jspecify.annotations.Nullable;

/**
 * Leniently parses the JSON arguments of a tool execution request.
 * Shared by the tool executor and the tool guardrail requests so both interpret arguments identically.
 *
 * @since 1.25.0
 */
@Internal
public class ToolArgumentsParser {

    private static final Pattern TRAILING_COMMA_PATTERN = Pattern.compile(",(\\s*[}\\]])");
    private static final Pattern LEADING_TRAILING_QUOTE_PATTERN = Pattern.compile("^\"|\"$");
    private static final Pattern ESCAPED_QUOTE_PATTERN = Pattern.compile("\\\\\"");

    private static final JsonFactory DECIMAL_ARGUMENTS_JSON_FACTORY = new JsonFactory()
            .enable(JsonParser.Feature.ALLOW_COMMENTS)
            .enable(JsonParser.Feature.ALLOW_TRAILING_COMMA)
            .enable(JsonParser.Feature.ALLOW_SINGLE_QUOTES);

    private static final Type MAP_TYPE = Types.parameterized(Map.class, String.class, Object.class);

    private ToolArgumentsParser() {}

    /**
     * Converts a JSON arguments string to a map. Null or blank input, and the JSON literal {@code null}, give an
     * empty map.
     * If the first parse fails, the input is normalized (surrounding quotes removed, escaped quotes
     * unescaped, trailing commas removed) and parsed once more; a second failure propagates.
     *
     * @param arguments json string
     * @return the parsed map (mutable, unless it is empty), never {@code null}
     */
    public static Map<String, Object> argumentsAsMap(@Nullable String arguments) {
        // the JSON literal null parses to a null map, which Optional.map turns into an empty Optional
        return Optional.ofNullable(arguments)
                .filter(not(Utils::isNullOrBlank))
                .map(ToolArgumentsParser::parseLeniently)
                .orElseGet(Map::of);
    }

    /**
     * Converts JSON arguments to a map while retaining the original decimal tokens for selected parameters.
     *
     * <p>Untyped arguments continue to use the configured JSON codec's normal number types. Only the named,
     * top-level arguments are replaced with {@link BigDecimal} values when their JSON values are decimal numbers.
     * This is used by {@code DefaultToolExecutor} for parameters declared as {@code BigDecimal}.
     *
     * @param arguments JSON string
     * @param decimalArgumentNames names of parameters that require exact decimal parsing
     * @return the parsed map (mutable, unless it is empty), never {@code null}
     */
    public static Map<String, Object> argumentsAsMap(
            @Nullable String arguments, Set<String> decimalArgumentNames) {
        Map<String, Object> parsed = argumentsAsMap(arguments);
        if (parsed.isEmpty() || decimalArgumentNames.isEmpty()) {
            return parsed;
        }

        Map<String, Object> result = new LinkedHashMap<>(parsed);
        Map<String, BigDecimal> exactDecimals = parseSelectedDecimals(arguments, decimalArgumentNames);
        result.putAll(exactDecimals);
        return result;
    }

    private static Map<String, BigDecimal> parseSelectedDecimals(
            @Nullable String arguments, Set<String> decimalArgumentNames) {
        if (arguments == null || arguments.isBlank() || decimalArgumentNames.isEmpty()) {
            return Map.of();
        }

        Map<String, BigDecimal> exactDecimals = parseSelectedDecimalsFromJson(arguments, decimalArgumentNames);
        if (exactDecimals != null) {
            return exactDecimals;
        }

        String normalized = removeTrailingComma(normalizeJsonString(arguments));
        exactDecimals = parseSelectedDecimalsFromJson(normalized, decimalArgumentNames);
        return exactDecimals != null ? exactDecimals : Map.of();
    }

    private static @Nullable Map<String, BigDecimal> parseSelectedDecimalsFromJson(
            String json, Set<String> decimalArgumentNames) {
        Map<String, BigDecimal> exactDecimals = new LinkedHashMap<>();
        try (JsonParser parser = DECIMAL_ARGUMENTS_JSON_FACTORY.createParser(json)) {
            if (parser.nextToken() != JsonToken.START_OBJECT) {
                return null;
            }

            JsonToken token;
            while ((token = parser.nextToken()) != null && token != JsonToken.END_OBJECT) {
                if (token != JsonToken.FIELD_NAME) {
                    return null;
                }
                String fieldName = parser.currentName();
                JsonToken valueToken = parser.nextToken();
                if (decimalArgumentNames.contains(fieldName)) {
                    if (valueToken == JsonToken.VALUE_NUMBER_FLOAT) {
                        exactDecimals.put(fieldName, parser.getDecimalValue());
                    } else {
                        exactDecimals.remove(fieldName);
                        parser.skipChildren();
                    }
                } else {
                    parser.skipChildren();
                }
            }
            return exactDecimals;
        } catch (IOException ignored) {
            return null;
        }
    }

    /**
     * Parses the arguments like {@link #argumentsAsMap(String)}, into a deep, unmodifiable map: nested objects are maps,
     * nested arrays are lists, and JSON {@code null} values are kept as {@code null} map values.
     *
     * @throws ToolArgumentsException if the arguments are not a valid JSON object
     */
    public static Map<String, Object> argumentsAsReadOnlyMap(@Nullable String arguments) {
        try {
            return readOnlyMap(argumentsAsMap(arguments));
        } catch (RuntimeException e) {
            throw new ToolArgumentsException(
                    "Tool arguments are not a valid JSON object: %s".formatted(e.getMessage()), e);
        }
    }

    private static Map<String, Object> readOnlyMap(Map<?, ?> map) {
        // JSON null values are kept, which the map collectors do not allow
        Map<String, Object> copy = new LinkedHashMap<>();
        map.forEach((key, value) -> copy.put(String.valueOf(key), readOnly(value)));
        return Collections.unmodifiableMap(copy);
    }

    private static Object readOnly(Object value) {
        Object readOnly = value;

        if (value instanceof Map<?, ?> map) {
            readOnly = readOnlyMap(map);
        } else if (value instanceof List<?> list) {
            readOnly = list.stream().map(ToolArgumentsParser::readOnly).toList();
        }

        return readOnly;
    }

    private static @Nullable Map<String, Object> parseLeniently(String arguments) {
        try {
            return Json.fromJson(arguments, MAP_TYPE);
        } catch (Exception ignored) {
            return Json.fromJson(removeTrailingComma(normalizeJsonString(arguments)), MAP_TYPE);
        }
    }

    /**
     * Removes trailing commas before closing braces or brackets in JSON strings.
     *
     * @param json the JSON string
     * @return the corrected JSON string
     */
    static String removeTrailingComma(String json) {
        if (isNullOrEmpty(json)) {
            return json;
        }
        return TRAILING_COMMA_PATTERN.matcher(json).replaceAll("$1");
    }

    /**
     * Normalizes a JSON string by removing leading and trailing quotes and unescaping internal double quotes.
     *
     * @param arguments the raw JSON string
     * @return the normalized JSON string
     */
    static String normalizeJsonString(String arguments) {
        if (isNullOrEmpty(arguments)) {
            return arguments;
        }

        Matcher leadingTrailingMatcher = LEADING_TRAILING_QUOTE_PATTERN.matcher(arguments);
        String normalizedJson = leadingTrailingMatcher.replaceAll("");
        return ESCAPED_QUOTE_PATTERN.matcher(normalizedJson).replaceAll("\"");
    }
}
