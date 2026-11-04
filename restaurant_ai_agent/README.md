# Restaurant AI Agent

A LangGraph-based restaurant ordering system that simulates the complete order-to-delivery process with retry logic and state management.

## Features

- **4 Main Nodes**: `take_order` → `cook_order` → `serve_order` → `generate_bill`
- **Shared State Board**: `order_details` tracks all order information throughout the process
- **Retry Logic**:
  - Take Order: Max 3 retries for invalid menu items
  - Cook Order: Max 2 retries for damaged food
  - Serve Order: Max 2 retries for delivery failures (triggers re-cooking)
- **Menu Management**: 8 items with prices and quantity tracking
- **Bill Generation**: Automatic calculation with 10% tax
- **Comprehensive Evaluation Suite**: Tests all scenarios

## Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│ take_order  │────▶│ cook_order  │────▶│ serve_order │────▶│generate_bill│
│  (3 retries)│     │ (2 retries) │     │ (2 retries) │     │             │
└─────────────┘     └─────────────┘     └─────────────┘     └─────────────┘
       │                   │                   │                   │
       ▼                   ▼                   ▼                   ▼
   ┌─────────────────────────────────────────────────────────────────┐
   │                    SHARED STATE (order_details)                 │
   │  • item_ordered, quantity, price_per_item                       │
   │  • order_status, cooking_status, serve_status                   │
   │  • retry counters & max retries                                 │
   │  • subtotal, tax, total, bill_generated                         │
   │  • messages (user-facing)                                       │
   └─────────────────────────────────────────────────────────────────┘
```

## Installation

```bash
cd restaurant_ai_agent
pip install -r requirements.txt
```

## Usage

### Basic Usage

```python
from restaurant_agent import run_restaurant_agent, print_order_summary

# Process an order
result = run_restaurant_agent("pizza")
print_order_summary(result)
```

### Run Demos

```bash
python example_usage.py
```

### Run Evaluation Suite

```bash
python eval_suite.py
```

This will run comprehensive tests and save results to `eval_results.json`.

## Menu

| Item | Price | Initial Quantity |
|------|-------|-----------------|
| Pizza | $12.99 | 10 |
| Burger | $8.99 | 15 |
| Pasta | $10.99 | 12 |
| Salad | $7.99 | 20 |
| Soup | $5.99 | 15 |
| Steak | $19.99 | 8 |
| Fish | $16.99 | 10 |
| Chicken | $14.99 | 12 |

## State Tracking

The `order_details` shared state tracks:

- **Order Info**: item_ordered, quantity, price_per_item
- **Status**: order_status, cooking_status, serve_status
- **Retries**: take_order_retries, cook_order_retries, serve_order_retries
- **Limits**: max_take_order_retries (3), max_cook_order_retries (2), max_serve_order_retries (2)
- **Billing**: subtotal, tax (10%), total, bill_generated
- **Messages**: User-facing messages at each step

## Retry Logic Details

### Take Order (Max 3 Retries)
- Validates user input against menu
- If item not in menu: "Order doesn't exist, please order something from menu"
- After 3 failures: Order fails with error message

### Cook Order (Max 2 Retries)
- 70% success rate, 30% chance of damaged food
- If damaged: Retries cooking (up to 2 times)
- After 2 failures: "Sorry for the inconvenience, your order can't be served due to some unexpected reasons"

### Serve Order (Max 2 Retries)
- 80% success rate, 20% chance of delivery failure
- Failures include: weather, vehicle breakdown, kitchen emergency, road closure, staff shortage
- On failure: Triggers re-cook by calling `cook_order` again (resets cook retries)
- After 2 failures: Detailed error with reasons

## Evaluation Suite

The evaluation suite (`eval_suite.py`) tests:

1. **Valid Order Processing**: End-to-end flow for all menu items
2. **Invalid Order Handling**: Rejection with proper error messages
3. **Cooking Retries**: Retry logic when food is damaged
4. **Delivery Retries**: Retry logic with re-cooking trigger
5. **Bill Generation**: Accuracy of subtotal, tax (10%), total
6. **State Tracking**: All required fields present and correct
7. **Menu Availability**: Quantity tracking
8. **Max Retry Limits**: Configuration verification
9. **Error Messages**: Appropriate user-facing messages
10. **Multiple Orders**: Sequential order handling

## Output Files

- `eval_results.json`: Detailed test results
- `benchmark_results.json`: Performance benchmarks

## Example Output

```
=== RESTAURANT MENU ===
Item             Price      Available
-----------------------------------
Pizza            $12.99     10
Burger           $8.99      15
...

--- ORDER PROCESS SUMMARY ---
Attempt 1: User requested 'pizza'
Order confirmed: Pizza - $12.99
Cooking attempt 1 for pizza...
Food cooked successfully: Pizza
Delivery attempt 1 for pizza...
Food served successfully: Pizza

==================================================
           FINAL BILL
==================================================
Item: Pizza
Quantity: 1
Price per item: $12.99
----------------------------------------
Subtotal: $12.99
Tax (10%): $1.30
----------------------------------------
TOTAL: $14.29
==================================================
Thank you for dining with us!
==================================================
```

## Files

- `restaurant_agent.py` - Main agent implementation
- `eval_suite.py` - Comprehensive evaluation suite
- `example_usage.py` - Usage demonstrations
- `requirements.txt` - Dependencies
- `README.md` - This file

## License

MIT License